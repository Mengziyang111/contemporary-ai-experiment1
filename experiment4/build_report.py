"""Fill the supplied LaTeX template with measured results; keep its preamble."""
import csv,json,shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from data import load_bundle
from models import build_model
ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'output'/'experiment4'
TEMPLATE=ROOT/'report_template.tex'
def esc(s):
    for a,b in [('\\',r'\textbackslash{}'),('_',r'\_'),('&',r'\&'),('%',r'\%'),('#',r'\#')]: s=str(s).replace(a,b)
    return s
def main():
    OUT.mkdir(parents=True,exist_ok=True); figdir=OUT/'figures';figdir.mkdir(exist_ok=True)
    shutil.copyfile(ROOT/'TeXGyreTermes.fontspec', OUT/'TeXGyreTermes.fontspec')
    results=ROOT/'results'; summary=json.loads((results/'summary.json').read_text(encoding='utf-8'))
    env=json.loads((results/'environment.json').read_text(encoding='utf-8'))
    selected=summary['models']; names={'rnn':'GRU','transformer':'Transformer','rnn_attention':'GRU+Attention'}
    fig,axes=plt.subplots(1,2,figsize=(7.4,2.8))
    figg,axg=plt.subplots(figsize=(7,2.2))
    for kind,item in selected.items():
        rows=list(csv.DictReader((results/'runs'/item['run']/'history.csv').open()))
        epochs=[int(r['epoch']) for r in rows]
        axes[0].plot(epochs,[float(r['train_nll']) for r in rows],label=names[kind]+' train',linestyle='--')
        axes[0].plot(epochs,[float(r['val_nll']) for r in rows],label=names[kind]+' valid')
        axes[1].plot(epochs,[float(r['val_bleu4']) for r in rows],label=names[kind])
        axg.plot(epochs,[float(r['grad_norm_mean']) for r in rows],label=names[kind])
    for ax in axes: ax.set_xlabel('Epoch');ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[0].set_ylabel('Token NLL'); axes[1].set_ylabel('Validation BLEU-4')
    fig.tight_layout();fig.savefig(figdir/'curves.pdf');plt.close(fig)
    axg.set(xlabel='Epoch',ylabel='Gradient norm\n(before clip)');axg.legend();axg.grid(alpha=.2);figg.tight_layout();figg.savefig(figdir/'gradients.pdf');plt.close(figg)
    torch.set_num_threads(2); bundle=load_bundle(ROOT/'data'); src,tgt=bundle['test'][0]
    ckpt=torch.load(results/'runs'/selected['rnn_attention']['run']/'best.pt',map_location='cpu',weights_only=False)
    model=build_model('rnn_attention',8000,dropout=.2).eval();model.load_state_dict(ckpt['model_state'])
    x=torch.tensor([src]); generated=model.generate(x)[0].tolist()
    with torch.no_grad(): _,weights=model(x,torch.tensor([[2]+generated[:-1]]),return_attention=True)
    fig,ax=plt.subplots(figsize=(7,3.4));im=ax.imshow(weights[0].numpy(),aspect='auto',cmap='Blues');fig.colorbar(im,ax=ax)
    tokens=lambda ids:[bundle['tokenizer'].id_to_token(i).replace('Ġ','_') for i in ids]
    ax.set_xticks(range(len(src)),tokens(src),rotation=60,ha='right',fontsize=7)
    ax.set_yticks(range(len(generated)),tokens(generated),fontsize=8)
    ax.set(xlabel='German source BPE tokens',ylabel='Generated English BPE tokens');fig.tight_layout();fig.savefig(figdir/'attention.pdf');plt.close(fig)
    runs=summary['selection']['candidates']
    runrows='\n'.join(f"{names[r['model_type']]} & {r['config']['lr']} & {r['parameters']:,} & {r['best_epoch']} & {r['best_val_bleu4']:.2f} & {r['training_seconds']:.1f} \\\\" for r in runs)
    metricrows='\n'.join(f"{names[k]} & "+' & '.join(f"{v['metrics'][m]:.3f}" for m in ['BLEU-1','BLEU-2','BLEU-4','ROUGE-L','BERTScore'])+r' \\' for k,v in selected.items())
    lengthrows='\n'.join(f"{names[k]} & "+' & '.join(f"{v['length_groups'][g]['BLEU-4']:.2f}" for g in ['short','medium','long'])+r' \\' for k,v in selected.items())
    examples=[]
    for idx in [0,1]:
        rows={k:json.loads((results/f'{k}_test_predictions.json').read_text(encoding='utf-8'))[idx] for k in selected}
        examples.append(r'\noindent\textbf{样例 '+str(idx)+r'}\quad 参考：'+esc(bundle['raw']['test'][idx]['en'])+r'\par'+'\n'+ '\n'.join(r'\noindent '+names[k]+': '+esc(rows[k]['prediction'])+r'\par' for k in selected))
    r=selected['rnn']['metrics'];t=selected['transformer']['metrics'];a=selected['rnn_attention']['metrics']
    body=r'''
\begin{center}
{\heiti\zihao{2} Seq2Seq 德英翻译实验报告}
\vspace{0.5cm}
\begin{tabular}{rlrl}
课程名称： & 当代人工智能 & 实验名称： & 实验四：序列生成\\
学生姓名： & 孟子阳 & 学生学号： & 10245501476\\
\end{tabular}
\end{center}
\noindent 代码仓库：\url{https://github.com/Mengziyang111/contemporary-ai-experiment1}\par
\section{实验目的}
以Multi30k德语描述到英语描述的翻译为序列生成任务，比较参数量接近的GRU与Transformer；通过完整验证集选择学习率和检查点，在原始测试集统一评估生成质量。进一步加入注意力，检验固定向量编码的局限，并观察梯度和词元对齐。
\section{实验环境}
Windows 11，Python 3.13，PyTorch 2.7.1+cu126，NVIDIA GeForce RTX 4060 Laptop GPU（8GB）。训练使用CUDA AMP，生成与BERTScore使用FP32，固定seed=42，cuDNN确定性设置开启。具体版本及数据校验值见environment.json。
\section{实验原理}
\subsection{问题定义}
给定源序列$x$，自回归模型分解条件概率：
\begin{equation}p(y|x)=\prod_{t=1}^{T}p(y_t|y_{<t},x).\end{equation}
GRU编码器将源序列映射为最终隐状态，初始化解码器；训练输入目标前缀，推断输入上一步生成词元。无注意力模型依赖固定长度的状态传递源信息。
\subsection{优化目标与注意力}
交叉熵忽略PAD位置，训练使用0.1标签平滑，记录的NLL另按未平滑目标计算。注意力模型令$\alpha_{tj}=\mathrm{softmax}_j(s_t^Th_j/\sqrt{256})$，将上下文$c_t=\sum_j\alpha_{tj}h_j$与解码状态拼接后预测。
Transformer由多头注意力、前馈网络、残差及层归一化构成，使用正弦位置编码；解码器因果遮罩防止读取未来目标，源/目标PAD及交叉注意力均使用补齐遮罩。
\clearpage
\section{实验方法}
\subsection{数据处理}
采用指定Multi30k数据集的原始训练、验证、测试划分，样本数分别为29,000/1,014/1,000，未重新划分、去重或截断。仅在训练集的两种语言上拟合8,000词元的共享Byte-level BPE，保留大小写。四种特殊标记PAD、UNK、BOS、EOS的ID依次为0至3；按批动态补齐。数据版本及SHA-256均有记录，验证与测试不参与词表学习。
\subsection{模型与训练设置}
三模型共享源/目标192维嵌入，并绑定目标输出权重，参数按唯一可训练张量计数。GRU编码器和解码器均为2层、隐藏256；Transformer为2层编码器、2层解码器、4个头、前馈维度512。GRU注意力模型增加拼接投影，其他结构相同。
每模型分别运行学习率0.001和0.0005，最多20轮，batch=128，dropout=0.2，AdamW权重衰减0.0001，梯度裁剪阈值1，余弦学习率降至初值的10\%。每轮对完整验证集进行贪心生成，以BLEU-4最高选检查点，平手时取较低NLL；连续5轮不改善则提前停止。三模型使用相同搜索预算。全程teacher forcing为1，推断时使用自身输出，可能存在曝光偏差。
\subsection{统一评估协议}
各模型内部先按验证集选学习率，冻结后一次性评估测试集。生成上限80词元、遇EOS结束，均使用FP32贪心解码。BLEU采用SacreBLEU、13a分词、大小写敏感、指数平滑，分别计算最高阶数为1/2/4的语料级累计BLEU，范围0--100。ROUGE-L为逐句F1平均，使用rouge-score默认不词干化，范围0--1。
BERTScore使用指定microsoft/deberta-large-mnli官方权重，取默认第18层、idf=False、rescale=False、慢分词器，报告逐句F1的平均值；本地路径仅用于离线读取相同权重。评估批大小64，不改变指标定义。
训练时间按GPU同步计时，包含前向、反向和更新；验证生成时间另记，表中不含验证及检查点写盘。注意训练NLL处于dropout启用和参数不断更新状态，而验证NLL为每轮结束时的eval模式。
\clearpage
\section{实验结果与分析}
\subsection{验证选型和计算开销}
\begin{table}[H]\centering\caption{六组完整验证对照；时间为实际训练累计秒数}
\begin{tabular}{lrrrrr}\toprule 模型&初始LR&参数量&最佳轮&验证BLEU-4&训练秒\\\midrule
''' + runrows + r'''
\bottomrule\end{tabular}\end{table}
基础GRU与Transformer参数量相差4.98\%，选中配置的训练耗时均约109秒。虽然Transformer单轮训练不显著更快，但第4轮验证BLEU-4已达30.17，超过基础GRU第20轮的19.12；它在相似参数量和训练预算下取得更高生成质量。所有比较限于本实验设置。
\begin{figure}[H]\centering\includegraphics[width=\textwidth]{figures/curves.pdf}\caption{选定学习率下的真实训练/验证NLL与完整验证集BLEU-4，未平滑曲线}\end{figure}
\subsection{独立测试指标}
\begin{table}[H]\centering\caption{官方1,000条测试集，统一贪心解码}
\begin{tabular}{lrrrrr}\toprule 模型&BLEU-1&BLEU-2&BLEU-4&ROUGE-L&BERTScore\\\midrule
''' + metricrows + r'''
\bottomrule\end{tabular}\end{table}
\clearpage
\begin{table}[H]\centering\caption{按源BPE长度分组的测试BLEU-4（不含BOS/EOS）}
\begin{tabular}{lrrr}\toprule 模型&不超过15&16--25&26及以上\\\midrule
''' + lengthrows + r'''
\bottomrule\end{tabular}\end{table}
短、中、长组分别有661、294、45条样本。长句上基础GRU降至9.55，注意力GRU为18.98，Transformer为22.41；注意力有助于缓解信息压缩损失，但仍未消除长句困难。各组难度可能不同，且长句样本少，不作显著性推断。
\subsection{生成实例与梯度}
以下按测试集原始索引取前两条。完整预测和逐句指标见结果文件。\par
'''+'\n'.join(examples)+r'''
\begin{figure}[H]\centering\includegraphics[width=.95\textwidth]{figures/gradients.pdf}\caption{每轮裁剪前的平均梯度范数；实际更新统一裁剪到1}\end{figure}
样例0中Transformer保留了帽子颜色，却把“盯着”误译为“拿着”；注意力GRU出现短语重复。样例1中基础GRU丢失犬类和草地，将场景误写成运动员与雪地；Transformer保留白色围栏等信息，仍未准确译出犬种。较高整体分数并不保证逐句正确。
\clearpage
\section{讨论}
''' + f"Transformer与基础GRU的测试BLEU-4分别为{t['BLEU-4']:.2f}和{r['BLEU-4']:.2f}，差值{t['BLEU-4']-r['BLEU-4']:+.2f}；注意力GRU相对基础GRU变化{a['BLEU-4']-r['BLEU-4']:+.2f}。这些实测差值用于检验并行注意力与固定状态瓶颈，而不能只根据架构名称判断优劣。\n" +f"三者BERTScore分别为{r['BERTScore']:.4f}、{t['BERTScore']:.4f}、{a['BERTScore']:.4f}（GRU、Transformer、注意力GRU）。BLEU偏重词面连续片段，语义指标关注上下文表示，因此应结合输出中的遗漏、重复和属性误译解释差异。\n"+r'''
\begin{figure}[H]\centering\includegraphics[width=.95\textwidth]{figures/attention.pdf}\caption{固定测试样例0的GRU注意力热图；纵轴为实际生成词元，横轴为德语BPE词元，下划线表示词前空格}\end{figure}
热图按生成前缀重新计算，每行在非PAD源位置上归一化；用于展示预测与源位置的关联，不构成因果解释。BPE将词拆成子词，因此单个源词可对应多个高权重位置。
单种子、单一短句数据集和有限学习率搜索是本实验的主要限制。未进行预训练，也未通过测试集调参；结果不代表更长句、其他语言或更大规模数据上的排序。后续可在保持测试隔离的前提下增加种子、按句长分组评估，并在验证集比较束搜索。
\section{实验总结}
本实验完成了参数量接近的GRU与Transformer训练、两档学习率对照及统一测试，并实现注意力GRU。提交代码保留训练/验证日志、选择记录与评估结果；数据集和全部模型权重仅在本地保留，不进入提交压缩包。复现按README依次执行数据准备、训练、评估和报告构建。
\begin{thebibliography}{9}
\bibitem{cho} Cho K, et al. Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation. EMNLP, 2014.
\bibitem{luong} Luong M, et al. Effective Approaches to Attention-based Neural Machine Translation. EMNLP, 2015.
\bibitem{vaswani} Vaswani A, et al. Attention Is All You Need. NeurIPS, 2017.
\bibitem{bert} Zhang T, et al. BERTScore: Evaluating Text Generation with BERT. ICLR, 2020.
\end{thebibliography}
\end{document}
'''
    original=TEMPLATE.read_text(encoding='utf-8'); preamble=original.split(r'\begin{document}')[0]+r'\begin{document}'
    (OUT/'report.tex').write_text(preamble+body,encoding='utf-8')
    print('Report source and figures generated from summary.json')
if __name__=='__main__':main()
