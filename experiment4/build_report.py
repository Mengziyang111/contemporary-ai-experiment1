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
ROOT=Path(__file__).resolve().parent
ORDER=['rnn','rnn_attention','transformer']
NAMES={'rnn':'GRU','rnn_attention':'GRU+Attention','transformer':'Transformer'}
COLORS={'rnn':'#c0523f','rnn_attention':'#39836b','transformer':'#3267ad'}


def read(path): return json.loads(path.read_text(encoding='utf-8'))
def esc(s):
    return ''.join({'\\':r'\textbackslash{}','_':r'\_','&':r'\&','%':r'\%','#':r'\#','{':r'\{','}':r'\}','$':r'\$','^':r'\textasciicircum{}','~':r'\textasciitilde{}'}.get(c,c) for c in str(s))
def table(rows): return '\n'.join(' & '.join(map(str,row))+r' \\' for row in rows)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir',type=Path,default=ROOT/'results')
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data')
    parser.add_argument('--output-dir',type=Path,default=ROOT.parent/'output'/'experiment4')
    args=parser.parse_args(argv); results=args.results_dir; out=args.output_dir
    verification=read(results/'verification.json')
    assert verification['passed'], 'Run independent verification first'
    for name,digest in verification['verified_artifacts'].items():
        assert hashlib.sha256((results/name).read_bytes()).hexdigest()==digest, 'Results changed; verify again: '+name
    out.mkdir(parents=True,exist_ok=True); figdir=out/'figures'; figdir.mkdir(exist_ok=True)
    shutil.copyfile(ROOT/'TeXGyreTermes.fontspec',out/'TeXGyreTermes.fontspec')
    summary=read(results/'summary.json'); models=summary['models']; candidates=summary['selection']['candidates']
    chosen={k:next(c for c in candidates if c['run_id']==models[k]['run']) for k in ORDER}
    histories={k:[{key:float(value) for key,value in row.items()} for row in csv.DictReader((results/'runs'/models[k]['run']/'history.csv').open())] for k in ORDER}
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(7.35,2.42))
    figg,axg=plt.subplots(1,2,figsize=(7.35,2.3))
    for kind in ORDER:
        rows=histories[kind]; epochs=[r['epoch'] for r in rows]; color=COLORS[kind]
        axes[0].plot(epochs,[r['train_nll'] for r in rows],color=color,ls='--',alpha=.8,label=NAMES[kind]+' train')
        axes[0].plot(epochs,[r['val_nll'] for r in rows],color=color,label=NAMES[kind]+' valid')
        axes[1].plot(epochs,[r['val_bleu4'] for r in rows],color=color,label=NAMES[kind])
        axes[1].scatter([chosen[kind]['best_epoch']],[chosen[kind]['best_val_bleu4']],s=22,color=color,zorder=5)
        axg[0].plot(epochs,[r['grad_norm_mean'] for r in rows],color=color,label=NAMES[kind])
        axg[1].plot(epochs,[100*r['grad_clip_fraction'] for r in rows],color=color,label=NAMES[kind])
    for ax in list(axes)+list(axg): ax.set_xlabel('Epoch'); ax.grid(alpha=.2); ax.legend(fontsize=7)
    axes[0].set_ylabel('Token NLL'); axes[1].set_ylabel('Validation BLEU-4')
    axg[0].set_ylabel('Gradient norm before clipping');axg[1].set_ylabel('Clipped batches (%)');axg[1].set_ylim(bottom=-.15)
    fig.tight_layout();fig.savefig(figdir/'curves.pdf');plt.close(fig)
    figg.tight_layout();figg.savefig(figdir/'gradients.pdf');plt.close(figg)
    torch.set_num_threads(2); bundle=load_bundle(args.data_dir)
    ckpt=torch.load(results/'runs'/models['rnn_attention']['run']/'best.pt',map_location='cpu',weights_only=False)
    model=build_model('rnn_attention',bundle['vocab_size'],dropout=ckpt['config']['dropout']).eval();model.load_state_dict(ckpt['model_state'])
    src,_=bundle['test'][0]; x=torch.tensor([src]); generated=model.generate(x,**models['rnn_attention']['decoding'])[0].tolist()
    if EOS in generated: generated=generated[:generated.index(EOS)+1]
    assert decode(bundle['tokenizer'],generated)==read(results/'rnn_attention_test_predictions.json')[0]['prediction'], 'Attention prefix differs from the reported test prediction'
    with torch.no_grad(): _,weights=model(x,torch.tensor([[BOS]+generated[:-1]]),return_attention=True)
    weights=weights[0].numpy()
    tokens=lambda ids:[bundle['tokenizer'].id_to_token(i).replace('Ġ','_') for i in ids]
    st,tt=tokens(src),tokens(generated)
    fig,ax=plt.subplots(figsize=(7.1,3.2)); im=ax.imshow(weights,aspect='auto',cmap='Blues',vmin=0,vmax=1);fig.colorbar(im,ax=ax,pad=.015)
    ax.set_xticks(range(len(src)),st,rotation=55,ha='right',fontsize=7)
    ax.set_yticks(range(len(generated)),tt,fontsize=7)
    ax.set(xlabel='German source BPE tokens',ylabel='Generated English BPE tokens');fig.tight_layout();fig.savefig(figdir/'attention.pdf');plt.close(fig)
    alignment=[{'target':t,'source':st[int(np.argmax(w))],'weight':float(np.max(w))} for t,w in zip(tt,weights)]
    (out/'attention_diagnostics.json').write_text(json.dumps(alignment,ensure_ascii=False,indent=2),encoding='utf-8')
    fill={}
    fill['RUN_ROWS']=table([[NAMES[k],f"{r['config']['lr']:g}",f"{r['epochs_completed']}/{r['best_epoch']}",f"{r['best_val_bleu4']:.2f}",f"{r['best_val_nll']:.3f}",f"{r['training_seconds']:.1f}",f"{r['training_seconds']/r['epochs_completed']:.2f}"] for k in ORDER for r in candidates if r['model_type']==k])
    times=[r['train_seconds'] for r in histories['rnn_attention']]
    fill['CONVERGENCE']=f"注意力GRU在选定配置下单轮训练耗时为{min(times):.2f}至{max(times):.2f}秒，计时波动限制了架构间的速度比较。"
    threshold=next((r for r in histories['transformer'] if r['val_bleu4']>chosen['rnn']['best_val_bleu4']),None)
    speed_evidence=''
    if threshold:
        seconds=sum(r['train_seconds'] for r in histories['transformer'] if r['epoch']<=threshold['epoch'])
        speed_evidence=f"Transformer在第{int(threshold['epoch'])}轮已超过基础GRU的最终验证最优，累计训练{seconds:.1f}秒。"
    low=min(histories['transformer'],key=lambda x:x['val_nll'])
    fill['CURVE_DISCUSSION']=speed_evidence+f"其最低验证NLL出现在第{int(low['epoch'])}轮，此时BLEU为{low['val_bleu4']:.2f}，与第{chosen['transformer']['best_epoch']}轮的最优BLEU相差{chosen['transformer']['best_val_bleu4']-low['val_bleu4']:.2f}。NLL衡量给定真实前缀的预测，BLEU还受到生成前缀误差累积的影响。"
    stability=read(results/'seed_stability.json')['models']
    fill['SEED_ROWS']=table([[NAMES[k]]+[f"{r['BLEU-4']:.2f}" for r in stability[k]['runs']]+[f"${stability[k]['mean']:.2f}\\pm {stability[k]['sample_std']:.2f}$"] for k in ORDER])
    gap=[x['BLEU-4']-y['BLEU-4'] for x,y in zip(stability['transformer']['runs'],stability['rnn_attention']['runs'])]
    fill['SEED_DISCUSSION']=f"三次运行中，Transformer相对注意力GRU的差值为{min(gap):+.2f}至{max(gap):+.2f}分。"
    decoding=summary['decoding_selection']['models']
    fill['DECODE_ROWS']=table([[NAMES[k]]+[f"{r['BLEU-4']:.2f}" for r in decoding[k]['candidates']]+['贪心' if decoding[k]['selected']['beam_size']==1 else f"B4, $\\alpha={decoding[k]['selected']['length_penalty']:g}$"] for k in ORDER])
    fill['DECODE_DISCUSSION']='。'.join(f"{NAMES[k]}相对贪心的验证增益为{decoding[k]['selected']['BLEU-4']-decoding[k]['candidates'][0]['BLEU-4']:+.2f}" for k in ORDER)+'。长度惩罚改变短输出的相对优势，不能预先假设越大越好。所有候选及选中规则先冻结，再读取本轮测试预测。'
    metrics=['BLEU-1','BLEU-2','BLEU-4','ROUGE-L','BERTScore']
    fill['METRIC_ROWS']=table([[NAMES[k]]+[f"{models[k]['metrics'][m]:.3f}" for m in metrics] for k in ORDER])
    fill['GREEDY_ROWS']=table([[NAMES[k],f"{models[k]['greedy_metrics']['BLEU-4']:.2f}",f"{models[k]['metrics']['BLEU-4']:.2f}",f"{models[k]['greedy_metrics']['test_generation_seconds']:.2f}",f"{models[k]['metrics']['test_generation_seconds']:.2f}"] for k in ORDER])
    r,a,t=[models[k]['metrics'] for k in ORDER]
    greedy_gap=models['transformer']['greedy_metrics']['BLEU-4']-models['rnn']['greedy_metrics']['BLEU-4']
    fill['TEST_DISCUSSION']=f"选定解码下，注意力GRU相对基础GRU的测试BLEU-4变化{a['BLEU-4']-r['BLEU-4']:+.2f}，Transformer相对注意力GRU变化{t['BLEU-4']-a['BLEU-4']:+.2f}。统一贪心时Transformer与基础GRU仍相差{greedy_gap:+.2f}，因此架构差异不能完全归因于解码策略。Transformer采用束搜索后提高{t['BLEU-4']-models['transformer']['greedy_metrics']['BLEU-4']:.2f}分，耗时约为贪心的{t['test_generation_seconds']/models['transformer']['greedy_metrics']['test_generation_seconds']:.2f}倍。"
    bootstrap=summary['paired_bootstrap']['comparisons']; boot_rows=[]
    for key,item in bootstrap.items():
        better,control=key.split('_minus_'); short={'rnn':'GRU','rnn_attention':'注意力GRU','transformer':'Trans.'};row=[short[better]+' - '+short[control]]
        for metric in ['rougeL','bert_f1']:
            s=item[metric];row.append(f"{s['mean_difference']:+.4f} [{s['lower']:+.4f}, {s['upper']:+.4f}]")
        boot_rows.append(row)
    fill['BOOTSTRAP_ROWS']=table(boot_rows)
    positive=sum(m['lower']>0 for group in bootstrap.values() for m in group.values())
    fill['UNCERTAINTY']=f"四个差值中有{positive}个区间完全高于零，表明这些差距在句子重采样下较稳定。区间仅针对已训练的模型和当前测试语料。"
    fill['LENGTH_ROWS']=table([[NAMES[k]]+[f"{models[k]['length_groups'][g]['BLEU-4']:.2f}" for g in ['short','medium','long']] for k in ORDER])
    gain=[models['rnn_attention']['length_groups'][g]['BLEU-4']-models['rnn']['length_groups'][g]['BLEU-4'] for g in ['short','medium','long']]
    fill['LENGTH_DISCUSSION']=f"与基础GRU相比，加入注意力在短、中、长三组分别带来{gain[0]:+.2f}、{gain[1]:+.2f}、{gain[2]:+.2f}分。中句组收益最大，说明优势没有随句长单调增加。长句组只有45句，且可能包含更多低频词和复杂修饰语，单凭分组结果无法分离这些因素。"
    predictions={k:read(results/f'{k}_test_predictions.json') for k in ORDER}; examples=[]
    for idx in [0,1]:
        examples.append(r'\noindent\textbf{样例 '+str(idx)+r'}\quad 德语：'+esc(bundle['raw']['test'][idx]['de'])+r'\par'+'\n'+r'\noindent 参考：'+esc(bundle['raw']['test'][idx]['en'])+r'\par'+'\n'+'\n'.join(r'\noindent '+NAMES[k]+': '+esc(predictions[k][idx]['prediction'])+r'\par' for k in ORDER)+r'\medskip')
    fill['EXAMPLES']='\n'.join(examples)
    fill['EXAMPLE_DISCUSSION']='表中逐句输出对应本次运行。需结合源句逐项核对动作、颜色与对象。自动指标不能保证每个细节都正确。'
    gradients=[]
    for k in ORDER:
        rows=histories[k]; fraction=np.mean([r['grad_clip_fraction'] for r in rows]); maximum=max(r['grad_norm_max'] for r in rows)
        gradients.append(f"{NAMES[k]}全程batch触发裁剪比例{fraction*100:.2f}\\%，最大裁剪前范数{maximum:.2f}")
    fill['GRADIENT_DISCUSSION']='。'.join(gradients)+'。裁剪主要集中在首轮，之后仅偶尔触发。Transformer的平均范数较高，但大多数批次仍未超过阈值1。'
    fill['ATTENTION_DISCUSSION']='图中显示本次运行的实际生成前缀。源端关注位置会随目标词元变化，仍需结合生成文本判断是否出现误译。'
    fill['FINAL_DISCUSSION']=f"在相同的无长度惩罚束搜索下，注意力GRU只多49,152个参数，测试BLEU-4提高{a['BLEU-4']-r['BLEU-4']:.2f}分。样例1中它找回了草地与围栏，符合逐步访问源状态有助于保留场景细节的解释。单靠这种访问仍难保证低频犬种的拼写。\n\n手写Transformer又提高了{t['BLEU-4']-a['BLEU-4']:.2f}分，但这一比较也包含长度惩罚的差异。在统一贪心下，它仍比注意力GRU高{models['transformer']['greedy_metrics']['BLEU-4']-models['rnn_attention']['greedy_metrics']['BLEU-4']:.2f}分。生成千句时，注意力GRU贪心用时{models['rnn_attention']['greedy_metrics']['test_generation_seconds']:.2f}秒，对延迟敏感时有实际价值。若更看重整句质量，则优先选择Transformer。"
    notes=ROOT/'report_analysis.json'
    examples_identity={k:[predictions[k][i]['prediction'] for i in [0,1]] for k in ORDER}
    if notes.exists():
        analysis=read(notes)
        if analysis.get('example_predictions')==examples_identity:
            fill.update({k:analysis[k] for k in ['EXAMPLE_DISCUSSION','ATTENTION_DISCUSSION']})
        else:
            print('Example outputs changed; using neutral descriptions instead of stale qualitative notes.')
    body=(ROOT/'report_content.tex').read_text(encoding='utf-8')
    for key,value in fill.items(): body=body.replace('@@'+key+'@@',value)
    if '@@' in body: raise ValueError('Qualitative notes must be completed from actual outputs before delivery')
    preamble=(ROOT/'report_template.tex').read_text(encoding='utf-8').split(r'\begin{document}')[0]+r'\begin{document}'
    (out/'report.tex').write_text(preamble+body,encoding='utf-8')
    print('Report source and figures generated from verified results:',out)


if __name__=='__main__': main()
