"""Build figures and the report from verified results, preserving the supplied preamble."""
import argparse, csv, hashlib, json, shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from data import load_bundle, decode
from models import build_model, BOS, EOS
from analyze_results import PRIMARY, ORDER

ROOT=Path(__file__).resolve().parent
NAMES=dict(zip(ORDER, ['GRU','GRU+Attn','Post-LN','BiGRU+Attn','Pre-LN']))
COLORS=dict(zip(ORDER, ['#ba4a30','#178069','#265bad','#9c4292','#ba7915']))


def variant_conclusion(paired):
    changes=[paired['architecture_'+k]['delta'] for k in ('bigru_attention','pre_ln')]
    def interpret(key):
        ci=paired['architecture_'+key]
        if ci['lower']>0: return '区间完全高于零'
        if ci['upper']<0: return '区间完全低于零'
        return '区间包含零，差异方向尚不确定'
    return (f"固定贪心解码，双向编码相对单向注意力GRU为{changes[0]:+.2f}分，{interpret('bigru_attention')}。"
            f"Pre-LN相对Post-LN为{changes[1]:+.2f}分，{interpret('pre_ln')}。")


def read(path): return json.loads(path.read_text(encoding='utf-8'))
def esc(s):
    return ''.join({'\\':r'\textbackslash{}','_':r'\_','&':r'\&','%':r'\%','#':r'\#','{':r'\{','}':r'\}','$':r'\$','^':r'\textasciicircum{}','~':r'\textasciitilde{}'}.get(c,c) for c in str(s))
def table(rows): return '\n'.join(' & '.join(map(str,row))+r' \\' for row in rows)


def budget_table(timing, chosen):
    """A short wall-clock budget may end before the first validation pass."""
    def score(x):
        return '--' if x is None else f"{x:.2f}"
    def by_model(fn):
        return table([[NAMES[k]]+fn(k) for k in ORDER])
    fill={}
    fill['TIME_ROWS']=by_model(lambda k:[score(timing[k]["budget_seconds"][str(sec)]["best"])
                                         for sec in (60,120,180,240)]+[f"{timing[k]['first_20_best']:.2f}"])
    a,b=timing['rnn_attention']['epoch_seconds_range']
    at120=[timing[k]['budget_seconds']['120']['best'] for k in ORDER]
    stopped=[k for k in ORDER if timing[k]['budget_seconds']['240']['finished_early']]
    note='、'.join(NAMES[k] for k in stopped)+'在240秒前停止，沿用已得最优值。' if stopped else ''
    if any(timing[k]['budget_seconds']['60']['best'] is None for k in ORDER):
        note+="表中--表示预算内未完成首轮。"
    comparisons=[]
    for i,j,label in [(3,1,'双向与单向注意力GRU'),(4,2,'Pre-LN与Post-LN')]:
        if at120[i] is not None and at120[j] is not None:
            comparisons.append(f"{label}相差{at120[i]-at120[j]:+.2f}分")
    sentence='120秒内，'+'，'.join(comparisons)+'。' if comparisons else ''
    fill['TIME_TEXT']=(note+""+sentence+
                       "相较前 20 轮，GRU、单向注意力 GRU 与 Post-LN 全程的最佳验证值分别提高"
                       + '、'.join(f"{timing[k]['final_best']-timing[k]['first_20_best']:.2f}" for k in PRIMARY)
                       +f"分。前20轮沿用60轮调度。单向注意力GRU每轮耗时在{a:.2f}至{b:.2f}秒间波动，速度比较受当时负载等因素影响。")
    if None not in (at120[4], at120[2]) and abs(at120[4]-at120[2])<.1 and timing['pre_ln']['final_best']<timing['transformer']['final_best'] and chosen['pre_ln']['best_epoch']<chosen['transformer']['best_epoch']:
        fill['TIME_TEXT']+=("两种Transformer早期表现接近。"
            "Pre-LN更早达到自身峰值，"
            "Post-LN在后续轮次仍有提升，短时排名不足以判断最终表现。")
    return fill



def extension_fields(results, components):
    """Keep the original table separate from the validation-gated follow-up."""
    report=read(results/'checkpoint_average.json')
    choices=report['protocol']['checkpoints']
    gate=report['gate']
    rows=[]
    for seed in ('42','43','44'):
        metrics=report['metrics'][seed]
        epochs=','.join(map(str,choices[seed]['epochs']))
        g,b=metrics['greedy'],metrics['beam4']
        rows.append([seed,epochs,f"{g['best']:.2f}",f"{g['average']:.2f}",
                     f"{g['average']-g['best']:+.2f}",f"{b['best']:.2f}",f"{b['average']:.2f}"])
    accepted=gate['evaluate_test']
    text=(f"三次贪心差值均值为 {gate['mean_delta']:+.2f} 分，"
          f"其中 {sum(x>=0 for x in gate['greedy_delta'])} 次非负。")
    if max(gate['greedy_delta']) < 0:
        text = f"三个种子的贪心分数均下降，平均下降 {-gate['mean_delta']:.2f} 分。"
    if accepted:
        row=report['test']
        metrics=row['metrics']
        d=row['paired']['BLEU-4']
        note=('差值区间包含零，尚不能断定有稳定改善。' if d['lower']<=0<=d['upper']
              else ('差值区间高于零。' if d['lower']>0 else '差值区间低于零。'))
        text+=("三项条件均满足。种子 42 平均模型的测试 BLEU-1、2、4 分别为 "
               f"{metrics['BLEU-1']:.2f}、{metrics['BLEU-2']:.2f}、{metrics['BLEU-4']:.2f}，"
               f"ROUGE-L 为 {metrics['ROUGE-L']:.4f}，BERTScore 为 {metrics['BERTScore']:.4f}。"
               f"比同束宽的最佳单轮模型，BLEU-4 相差 {d['delta']:+.2f} "
               f"[{d['lower']:+.2f}, {d['upper']:+.2f}]。"+note)
    else:
        reason='、'.join(k for k,passed in zip(
            ['平均提升不足 0.30 分','非负种子不足两个','种子 42 的束搜索分数下降'],gate['checks']) if not passed)
        if not any(gate['checks']):
            text += "三项条件均未满足，故未在测试集上评估平均模型。"
        else:
            text += reason + "，未对平均模型做测试。"
    counts = [row['scores']['average']['tokens'] < row['scores']['best']['tokens']
              for mode in components.values() for row in mode['seeds'].values()]
    if all(counts):
        text += "六组译文按 13a 分词后，总长都缩短了。"
    text += (r"将 BLEU-4 写成 $bP$，$b$ 为语料短句惩罚，$P$ 为 1 到 4 元修正精度的百分制几何均值。"
             r"逐对分解 $\Delta(bP)=\bar P\Delta b+\bar b\Delta P$，横线表示两端均值。")
    for mode, name in [('greedy', '贪心'), ('beam4', '束宽 4 ')]:
        effects = components[mode]['mean']
        text += (f"{name}的两项平均变化为 {effects['length_term']:+.3f} 和 "
                 f"{effects['precision_term']:+.3f} 分。")
    example = components['greedy']['seeds']['43']
    if example['precision_term'] > 0 and example['delta'] < 0:
        text += (f"种子 43 的贪心译文中，匹配项增加 {example['precision_term']:.3f} 分，"
                 f"仍抵不过短句惩罚项带来的 {-example['length_term']:.3f} 分降幅。")
    text += "这是事后分解，无法据此判定漏译。"
    output={'AVG_ROWS':table(rows),'AVG_TEXT':text}
    path=results/'cache_benchmark.json'
    if not path.exists():
        output['CACHE_TEXT']="本次没有 CUDA 计时记录。"
        return output
    timing=read(path)
    summary=[]
    for name,model in [('贪心','greedy'),('束宽 4','beam4')]:
        measured=timing['results'][model]
        stats=measured['summary']
        x,y=stats['original'],stats['cached']
        lo=stats['min_token_difference_sentences']
        hi=stats['token_difference_sentences']
        changed=str(lo) if lo==hi else f"{lo} 至 {hi}"
        gap=y['BLEU-4']-x['BLEU-4']
        change=(f"每次有 {changed} 句词元不同，BLEU-4 中位数变化 {gap:+.3f} 分" if hi
                else "各轮逐句词元相同")
        summary.append(f"{name}从 {x['median_seconds']:.2f} 秒变为 {y['median_seconds']:.2f} 秒"
                       f"（耗时比 {stats['median_time_speedup']:.2f}），"
                       f"峰值分配显存从 {x['peak_allocated_bytes']/2**20:.0f} 变为 "
                       f"{y['peak_allocated_bytes']/2**20:.0f} MiB，{change}。")
    records = list(timing['results'].values())
    if all(pair['measurements']['original']['seconds'] > pair['measurements']['cached']['seconds']
           for record in records for pair in record['pairs']):
        summary.append("每对测量中缓存版都更快。")
    if all(r['summary']['cached']['peak_allocated_bytes'] > r['summary']['original']['peak_allocated_bytes']
           for r in records):
        summary.append("保留中间张量的代价是峰值显存略增。")
    summary.append("束搜索同时复用历史状态和源端投影，无法从这组计时单独估计两者的贡献。")
    output['CACHE_TEXT']=''.join(summary)
    return output


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir',type=Path,default=ROOT/'results')
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data')
    parser.add_argument('--output-dir',type=Path,default=ROOT.parent/'output'/'experiment4'/'expanded')
    args=parser.parse_args(argv); results=args.results_dir; out=args.output_dir
    verification=read(results/'verification.json')
    assert verification['passed'], 'Run independent verification first'
    for name,digest in verification['verified_artifacts'].items():
        assert hashlib.sha256((results/name).read_bytes()).hexdigest()==digest, 'Results changed; verify again: '+name
    out.mkdir(parents=True,exist_ok=True); figdir=out/'figures'; figdir.mkdir(exist_ok=True)
    shutil.copyfile(ROOT/'TeXGyreTermes.fontspec',out/'TeXGyreTermes.fontspec')
    models, candidates, decoding, histories = {}, [], {}, {}
    for folder in [results, results/'variants']:
        summary=read(folder/'summary.json')
        models.update(summary['models'])
        candidates.extend(summary['selection']['candidates'])
        decoding.update(summary['decoding_selection']['models'])
        for k,item in summary['models'].items():
            with (folder/'runs'/item['run']/'history.csv').open(encoding='utf8') as f:
                histories[k]=[{key:float(value) for key,value in row.items()} for row in csv.DictReader(f)]
    chosen={k:next(c for c in candidates if c['run_id']==models[k]['run']) for k in ORDER}
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(7.35,2.45))
    figg,axg=plt.subplots(1,2,figsize=(7.35,1.92))
    for kind in ORDER:
        rows=histories[kind]; epochs=[r['epoch'] for r in rows]; color=COLORS[kind]
        axes[0].plot(epochs,[r['train_nll'] for r in rows],color=color,ls='--',alpha=.8)
        axes[0].plot(epochs,[r['val_nll'] for r in rows],color=color,label=NAMES[kind])
        axes[1].plot(epochs,[r['val_bleu4'] for r in rows],color=color,label=NAMES[kind])
        axes[1].scatter([chosen[kind]['best_epoch']],[chosen[kind]['best_val_bleu4']],s=22,color=color,zorder=5)
        axg[0].plot(epochs,[r['grad_norm_mean'] for r in rows],color=color,label=NAMES[kind])
        axg[1].plot(epochs,[100*r['grad_clip_fraction'] for r in rows],color=color,label=NAMES[kind])
    for ax in list(axes)+list(axg): ax.set_xlabel('Epoch'); ax.grid(alpha=.2); ax.legend(fontsize=6.6, ncol=2)
    axes[0].set_ylabel('Token NLL'); axes[1].set_ylabel('Validation BLEU-4')
    axg[0].set_ylabel('Pre-clip gradient norm');axg[1].set_ylabel('Clipped batches (%)');axg[1].set_ylim(bottom=-.15)
    axes[0].get_legend().remove(); axg[0].get_legend().remove()
    axg[1].legend(fontsize=6.6,ncol=2,loc='upper right')
    fig.tight_layout();fig.savefig(figdir/'curves.pdf');plt.close(fig)
    figg.tight_layout();figg.savefig(figdir/'gradients.pdf');plt.close(figg)
    torch.set_num_threads(2); bundle=load_bundle(args.data_dir)
    ckpt=torch.load(results/'runs'/models['rnn_attention']['run']/'best.pt',map_location='cpu',weights_only=False)
    model=build_model('rnn_attention',bundle['vocab_size'],dropout=ckpt['config']['dropout']).eval();model.load_state_dict(ckpt['model_state'])
    src,_=bundle['test'][0]; x=torch.tensor([src]); generated=model.generate(x,beam_size=1,max_len=80,length_penalty=.6)[0].tolist()
    if EOS in generated: generated=generated[:generated.index(EOS)+1]
    assert decode(bundle['tokenizer'],generated)==read(results/'rnn_attention_greedy_test_predictions.json')[0]['prediction'], 'Attention prefix differs from the reported test prediction'
    with torch.no_grad(): _,weights=model(x,torch.tensor([[BOS]+generated[:-1]]),return_attention=True)
    weights=weights[0].numpy()
    tokens=lambda ids:[bundle['tokenizer'].id_to_token(i).replace('Ġ','_') for i in ids]
    st,tt=tokens(src),tokens(generated)
    fig,ax=plt.subplots(figsize=(7.1,2.44)); im=ax.imshow(weights,aspect='auto',cmap='Blues',vmin=0,vmax=1);fig.colorbar(im,ax=ax,pad=.015)
    ax.set_xticks(range(len(src)),st,rotation=55,ha='right',fontsize=7)
    ax.set_yticks(range(len(generated)),tt,fontsize=7)
    ax.set(xlabel='German (BPE)',ylabel='English (BPE)');fig.tight_layout();fig.savefig(figdir/'attention.pdf');plt.close(fig)
    alignment=[{'target':t,'source':st[int(np.argmax(w))],'weight':float(np.max(w))} for t,w in zip(tt,weights)]
    (out/'attention_diagnostics.json').write_text(json.dumps(alignment,ensure_ascii=False,indent=2),encoding='utf-8')
    analysis=read(results/'analysis.json')
    timing=analysis['timing']
    paired=analysis['paired_corpus_bleu4']
    freq=analysis['frequency']
    changes=analysis['changes']
    fill={}
    def fmt_ci(key):
        ci=paired[key]
        return f"{ci['delta']:+.2f} [{ci['lower']:+.2f}, {ci['upper']:+.2f}]"
    def by_model(fn):
        return table([[NAMES[k]]+fn(k) for k in ORDER])

    fill['RUN_ROWS']=table([[NAMES[k],f"{r['config']['lr']:g}",f"{r['epochs_completed']}/{r['best_epoch']}",
                             f"{r['best_val_bleu4']:.2f}",f"{r['best_val_nll']:.3f}",f"{r['training_seconds']:.1f}",
                             f"{r['training_seconds']/r['epochs_completed']:.2f}"]
                            for k in ORDER for r in candidates if r['model_type']==k])
    low=min(histories['transformer'],key=lambda x:x['val_nll'])
    lr_score={(c['model_type'],c['config']['lr']):c['best_val_bleu4'] for c in candidates}
    lr_diff='、'.join(f"{lr_score[k,.001]-lr_score[k,.0005]:+.2f}" for k in PRIMARY)
    fill['CURVE_TEXT']=(f"初始学习率从0.0005调至0.001，GRU、单向注意力GRU和Post-LN的最佳验证BLEU-4分别变化{lr_diff}分。"
                        )
    fill['CURVE_INTERPRETATION']=(f"Post-LN的验证NLL在第{int(low['epoch'])}轮最低，BLEU-4为{low['val_bleu4']:.2f}，"
                        f"比第{chosen['transformer']['best_epoch']}轮的最佳值低{chosen['transformer']['best_val_bleu4']-low['val_bleu4']:.2f}分。"
                        "NLL使用真实前缀，BLEU还反映生成前缀中的错误如何累积。")
    fill.update(budget_table(timing, chosen))
    warm=[]
    for k in ['transformer','pre_ln']:
        with (results/'warmup'/k/'runs'/models[k]['run']/'history.csv').open(encoding='utf8') as f:
            rows=list(csv.DictReader(f))
        baseline=histories[k][:20]
        assert len(rows)==len(baseline)==20
        warm.append((max(float(r['val_bleu4']) for r in rows),
                     max(float(r['val_bleu4']) for r in rows)-timing[k]['first_20_best'],
                     float(rows[0]['val_bleu4'])-baseline[0]['val_bleu4'],100*float(rows[0]['grad_clip_fraction'])))
    fill['WARMUP_TEXT']=("种子42下，前三轮学习率依次为0.0001、0.00055、0.001，第4轮起与原60轮余弦曲线逐轮对齐。"
        f"Post-LN与Pre-LN的首轮验证BLEU-4变化为{warm[0][2]:+.2f}、{warm[1][2]:+.2f}分。"
        f"预热组前20轮最佳值分别为{warm[0][0]:.2f}、{warm[1][0]:.2f}，相对表2为{warm[0][1]:+.2f}、{warm[1][1]:+.2f}分。"
        "仅凭单种子前20轮无法判断收敛后的收益。")
    def score_rows(key):
        rows=[]
        for k in ORDER:
            item=models[k]
            m=item[key]
            name=NAMES[k]
            if key=='metrics':
                alpha=item['decoding']['length_penalty']
                name+=f" ({alpha:g})" if item['decoding']['beam_size']>1 else ' (贪心)'
            rows.append([name]+[f"{m[metric]:.3f}" for metric in ('BLEU-1','BLEU-2','BLEU-4','ROUGE-L','BERTScore')]
                        +[f"{m['test_generation_seconds']:.2f}"])
        return table(rows)
    fill['GREEDY_ROWS']=score_rows('greedy_metrics')
    fill['SELECTED_ROWS']=score_rows('metrics')
    bi=models['bigru_attention']['greedy_metrics']
    post=models['transformer']['greedy_metrics']
    cost=post['test_generation_seconds']/bi['test_generation_seconds']
    fill['PAIR_TEXT']=(f"固定贪心解码，GRU 加注意力的 BLEU-4 差值为 {fmt_ci('greedy_attention')}，"
                       f"双向相对单向注意力 GRU 为 {fmt_ci('architecture_bigru_attention')}，"
                       f"Pre-LN 相对 Post-LN 为 {fmt_ci('architecture_pre_ln')}。"
                       f"Post-LN 比双向注意力 GRU 多 300,608 个参数，BLEU-4 变化为 {fmt_ci('greedy_transformer_vs_bi')}，"
                       f"千句耗时为后者的 {cost:.2f} 倍。")
    widths=read(results/'beam_width.json')['models']
    def width(k,i):
        return widths[k]['rows'][i]['bleu4']
    fill['DECODE_ROWS']=by_model(lambda k:[f"{c['BLEU-4']:.2f}" for c in decoding[k]['candidates']]
                                  +[f"{width(k,i):.2f}" for i in (0,2)]+[fmt_ci('search_'+k)])
    def display(ci):
        return f"{ci['delta']:+.2f} [{ci['lower']:+.2f}, {ci['upper']:+.2f}]"
    changes_width=analysis['width8_minus4_valid']
    fill['WIDTH_TEXT']=(r"固定 $\alpha=0.6$，束宽从 4 增至 8 时，单向注意力 GRU 的验证 BLEU-4 变化为 "
                        f"{display(changes_width['rnn_attention'])}，双向为 {display(changes_width['bigru_attention'])}，"
                        f"Post-LN 为 {display(changes_width['transformer'])}。束宽 2 和 8 仅用于事后验证。")
    tm=models['transformer']
    ratio=tm['metrics']['test_generation_seconds']/tm['greedy_metrics']['test_generation_seconds']
    fill['SEARCH_TEXT']=(f"Post-LN 使用选定策略的千句耗时为贪心的 {ratio:.2f} 倍。"
                         "束宽增加后模型能保留更多候选，但排序依据与 BLEU 的计算目标不同。")
    if paired['search_bigru_attention']['lower']<=0<=paired['search_bigru_attention']['upper']:
        fill['SEARCH_TEXT']+="双向 GRU 的搜索增益区间包含零，尚不能确定它有稳定收益。"
    comparisons=read(results/'summary.json')['paired_bootstrap']['comparisons']
    value=comparisons['transformer_minus_rnn_attention']
    def semantic(metric):
        ci=value[metric]
        return f"{ci['mean_difference']:+.4f} [{ci['lower']:+.4f}, {ci['upper']:+.4f}]"
    fill['SEMANTIC_TEXT']=(f"各用选定策略，Post-LN 相对单向注意力 GRU 的 ROUGE-L 差值为 {semantic('rougeL')}，"
                           f"BERTScore F1 差值为 {semantic('bert_f1')}。"
                           "此时两个模型的长度惩罚也不同。若只考察结构，应看表 4。")
    fill['TRADEOFF']=(f"若按千句批量翻译的耗时选择，双向注意力 GRU 值得考虑。"
                      f"它用 {bi['test_generation_seconds']:.2f} 秒取得 {bi['BLEU-4']:.2f} 分，"
                      f"Post-LN 用 {post['test_generation_seconds']:.2f} 秒取得 {post['BLEU-4']:.2f} 分，均为贪心解码。"
                      "遇到犬种等低频名称，还需对照源文核查关键词。后续可以单独标注名称和动作，"
                      "统计这些信息有多少被正确保留，检验整句指标掩盖了哪些局部错误。")
    probes=read(results/'validation_probes.json')
    scores=probes['summary']['bleu4']
    preds=probes['predictions']
    def triplet(text):
        a=text.split()
        return any(x==y==z for x,y,z in zip(a,a[1:],a[2:]))
    def repeat_count(name):
        return sum(triplet(text) for text in preds[name])
    fill['PROBE_ROWS']=table([[NAMES[k]] + [f"{scores[k+'_'+m]:.2f}" for m in ('learned','uniform','shift')]
                              +[repeat_count(k+'_'+m) for m in ('learned','shift')]
                              for k in ('rnn_attention','bigru_attention')])
    def avg_length(name):
        return np.mean([len(s.split()) for s in preds[name]])
    fill['PROBE_TEXT']=(f"单向模型的平均输出长度从 {avg_length('rnn_attention_learned'):.2f} 词变为错移后的 "
                        f"{avg_length('rnn_attention_shift'):.2f} 词。错移后大量译句反复输出同一个词。"
                        "位置匹配对已训练模型很重要，但长输出也增加重复机会。干预改变了推断时的输入分布，"
                        "降幅包含后续错误的累积，不能当成从头训练注意力模型的净收益。")
    best=max((42,43,44),key=lambda seed:scores[f'transformer_{seed}'])
    diff=probes['summary']['paired'][f'ensemble_vs_{best}']
    delta=scores['ensemble']-np.mean([scores[f'transformer_{i}'] for i in (42,43,44)])
    boundary="差值区间包含零。" if diff['lower']<=0<=diff['upper'] else ""
    fill['ENSEMBLE_TEXT']=("三个 Post-LN 在同一前缀下各自屏蔽 PAD 和 BOS，"
                           "对各自的下一词概率取算术平均并贪心生成。"
                           f"验证 BLEU-4 为 {scores['ensemble']:.2f}，相对单模型均值为 {delta:+.2f} 分，"
                           f"相对最优单体（种子 {best}）为 {display(diff)}。{boundary}"
                           "参数总量增至 9,681,600。验证集已用于选轮，集成结果只作探索。")
    rare=freq['bins'][1]; common=freq['bins'][3]
    fill['FREQ_TEXT']=(f"在训练中出现1至5次的词共{rare['reference_tokens']}个参考词次，基础GRU匹配"
                       f"{rare['hits']['rnn']}次，Post-LN匹配{rare['hits']['transformer']}次。"
                       f"后者对出现至少 21 次的词能匹配{common['percent']['transformer']:.2f}\\%，低频档却只有"
                       f"{rare['percent']['transformer']:.2f}\\%。同一低频档中，单向与双向注意力GRU分别命中"
                       f"{rare['hits']['rnn_attention']}和{rare['hits']['bigru_attention']}次，Pre-LN命中{rare['hits']['pre_ln']}次。")
    fill['LENGTH_ROWS']=by_model(lambda k:[f"{models[k]['length_groups'][g]['BLEU-4']:.2f}" for g in ('short','medium','long')])
    gain=[models['rnn_attention']['length_groups'][g]['BLEU-4']-models['rnn']['length_groups'][g]['BLEU-4']
          for g in ('short','medium','long')]
    long_bi=models['bigru_attention']['length_groups']['long']['BLEU-4']-models['rnn_attention']['length_groups']['long']['BLEU-4']
    fill['LENGTH_TEXT']=("加入注意力后，短、中、长三组的增益分别为"+'、'.join(f"{x:+.2f}" for x in gain)
                         +f"分。长句中双向相对单向注意力GRU为{long_bi:+.2f}分。该组仅45句，词汇难度和解码设置也会影响比较。")
    tf=changes['transformer']
    fill['CHANGE_TEXT']=(f"Post-LN 从贪心改为束搜索后，改写的{tf['changed']}句中，{tf['down']}句的 BERTScore F1 下降，"
                         f"占{100*tf['down']/max(1,tf['changed']):.1f}\\%。搜索依据模型概率排序，无法直接保证参考句的语义得分。")
    grad=timing['transformer']; pre=timing['pre_ln']
    fill['GRAD_TEXT']=(f"Post-LN和Pre-LN无预热时首轮裁剪率为{grad['first_clip_percent']:.2f}\\%和{pre['first_clip_percent']:.2f}\\%，"
                       f"预热后为{warm[0][3]:.2f}\\%和{warm[1][3]:.2f}\\%。"
                       "学习率控制更新步长，裁剪检查的是更新前的梯度范数，降低初始学习率并不保证减少裁剪。")
    rows={k:read(results/f'{k}_test_predictions.json')[:2] for k in PRIMARY}
    greedy=read(results/'transformer_greedy_test_predictions.json')[:2]
    simple=lambda s:r'\noindent '+esc(s)+r'\par'
    fill['EXAMPLES']='\n'.join([simple('德语   '+bundle['raw']['test'][0]['de']),
        simple('参考   '+bundle['raw']['test'][0]['en'])])
    first={k:read((results if k in PRIMARY else results/'variants')/f'{k}_greedy_test_predictions.json')[0]
           for k in ORDER}
    fill['EXAMPLE_ROWS']=by_model(lambda k:[esc(first[k]['prediction']),f"{first[k]['bert_f1']:.3f}"])
    notes=read(ROOT/'report_analysis.json')
    exact=all([row['prediction'] for row in rows[k]]==notes['example_predictions'][k] for k in PRIMARY)
    fill['EXAMPLE_NOTE']='各行使用相同前缀生成规则。逐句F1仅用于定位差异。'
    if {k:v['prediction'] for k,v in first.items()}==notes['greedy_first']:
        fill['EXAMPLE_NOTE']=("德语anstarrt表示凝视。GRU误加了喝东西的动作，Post-LN误译为排练。两种注意力GRU都译出looking at，"
                              "比原词语气弱。Pre-LN用staring at最贴切。参考句原写作starring，计算指标时保留原文。")
    peaks={item['target']:item for item in alignment}
    fill['ATTN_TEXT']='每行在源端有效位置上归一化。高权重只说明预测时的关联，不能单独证明译文准确。'
    if all(x in peaks for x in ('_orange','_hat','_looking')):
        def peak(token):
            item=peaks[token]
            return esc(item['source'].lstrip('_'))+f"（{item['weight']:.3f}）"
        fill['ATTN_TEXT']=(f"生成orange、hat、looking时，峰值依次落在{peak('_orange')}、{peak('_hat')}和{peak('_looking')}。"
            "单向隐状态包含前文，峰值落在词尾并不代表该子词单独表达整个动作。")
    stability=read(results/'five_model_stability.json')['models']
    fill['SEED_ROWS']=table([[NAMES[k]]+[f"{r['BLEU-4']:.2f}" for r in stability[k]['runs']]
        +[f"${stability[k]['mean']:.2f}\\pm {stability[k]['sample_std']:.2f}$"] for k in ORDER])
    def paired_range(a,b):
        diffs=[x['BLEU-4']-y['BLEU-4'] for x,y in zip(stability[a]['runs'],stability[b]['runs'])]
        verdict='三次均领先' if min(diffs)>0 else ('三次均落后' if max(diffs)<0 else '排序随种子变化' if min(diffs)<0<max(diffs) else '存在平局')
        return f"{min(diffs):+.2f}至{max(diffs):+.2f}分，{verdict}"
    fill['STABILITY_TEXT']=(f"逐种子配对，双向相对单向注意力GRU为{paired_range('bigru_attention','rnn_attention')}。"
        f"Pre-LN相对Post-LN为{paired_range('pre_ln','transformer')}。"
        "三次训练只反映当前设置下的波动。")
    count=freq['train_sentences_containing']
    case=[simple('德语   '+bundle['raw']['test'][1]['de']),simple('参考   '+bundle['raw']['test'][1]['en']),simple('贪心   '+greedy[1]['prediction']),
          simple('选定   '+rows['transformer'][1]['prediction'])]
    case.append(f"训练英文中含Boston、terrier和连续短语Boston Terrier的句子数分别为"
                f"{count['boston']}、{count['terrier']}和{count['boston terrier']}。")
    if exact and greedy[1]['prediction']==notes['greedy_case_1']:
        case.append(f"德语原句给出了完整的 Boston Terrier。Post-LN 用束搜索恢复了草地和白围栏，却把正确的犬种改成 body of terrier。两种译文都把参考句中的 running 译成 walking。"
                    f"整句BERTScore从{greedy[1]['bert_f1']:.3f}升至{rows['transformer'][1]['bert_f1']:.3f}。"
                    "罕见名称的局部错误容易被其余短语的改善抵消。")
    fill['CASE_TEXT']='\n'.join(case)
    winner=max(ORDER,key=lambda k:models[k]['metrics']['BLEU-4'])
    fill['CONCLUSION']=(f"在约293万至323万参数的五个单轮模型中，{NAMES[winner]}的选定解码测试BLEU-4最高，"
        f"达到{models[winner]['metrics']['BLEU-4']:.2f}。"+variant_conclusion(paired))
    from bleu_breakdown import breakdown
    components = breakdown(read(results / 'checkpoint_average.json'),
                           [item['en'] for item in bundle['raw']['valid']])
    (out / 'bleu_breakdown.json').write_text(json.dumps(components, indent=2), encoding='utf8')
    fill.update(extension_fields(results, components))
    body=(ROOT/'report_content.tex').read_text(encoding='utf8')
    for key,value in fill.items():
        body=body.replace('@@'+key+'@@',value)
    if '@@' in body:
        raise ValueError('Unresolved report fields')
    template=(ROOT/'report_template.tex').read_bytes()
    header=template.split('本实验旨在'.encode())[0]
    for old,new in [('实验报告标题','Seq2Seq 德英翻译实验报告'),('实验一：模型训练与评估','实验四：序列生成'),
                    ('张三','孟子阳'),('2026000000','10245501476')]:
        assert header.count(old.encode())==1
        header=header.replace(old.encode(),new.encode())
    (out/'report.tex').write_bytes(header+body.encode('utf8'))
    print('Built from verified histories and predictions:',out)


if __name__=='__main__':
    main()
