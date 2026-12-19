# 作业四：Multi30k 德英翻译

孟子阳，10245501476

课程仓库：https://github.com/Mengziyang111/contemporary-ai-experiment1/tree/main/experiment4

比较参数接近的双层 GRU、GRU+Attention 和手写 Transformer。保留 Multi30k 原始 29000/1014/1000 划分，仅在训练集拟合共享 BPE。以完整验证集选学习率、检查点和解码策略，固定 seed42 进行最终测试；seed43、44 用于验证稳定性。

## 实测结果

官方测试集共 1,000 句。三个模型均以种子 42、初始学习率 0.001 的验证最优检查点测试。下表同时保留贪心解码的 BLEU-4，其他指标采用验证集选出的束搜索配置。

| 模型 | 参数量 | 贪心 BLEU-4 | BLEU-1 | BLEU-2 | BLEU-4 | ROUGE-L | BERTScore F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GRU | 3,074,048 | 26.02 | 60.12 | 45.39 | 28.15 | 0.5731 | 0.8044 |
| GRU+Attention | 3,123,200 | 36.25 | 68.65 | 55.65 | 37.42 | 0.6648 | 0.8514 |
| 手写 Transformer | 3,227,200 | 41.03 | 72.22 | 60.06 | 42.43 | 0.7034 | 0.8713 |

三种子验证 BLEU-4 均值与样本标准差分别为 25.38 ± 0.44、37.45 ± 0.46、41.98 ± 0.47。束宽均为 4，两个 GRU 的长度惩罚指数为 0，Transformer 为 1。详见[实验报告](report.pdf)和[评估记录](results/summary.json)。

## 安装

在本目录运行，实测环境为 Windows、Python 3.13.9、RTX 4060 Laptop 8GB、PyTorch 2.7.1+cu126。CPU 可运行但较慢；跨硬件或依赖版本不保证逐位一致。Linux/macOS 将命令中的 `.venv/Scripts/python` 替换为 `.venv/bin/python`，按本机平台安装 PyTorch。

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python prepare_data.py
.venv/Scripts/python check_models.py
.venv/Scripts/python check_reproduction.py
```

`prepare_data.py` 使用随结果保存的官方数据 revision 下载并核对 SHA-256，BPE 仅拟合训练集。评估模型固定为作业指定的 `microsoft/deberta-large-mnli`，权重约 1.62GB，需要本地磁盘空间和下载网络。

## 完整复现

```powershell
.venv/Scripts/python -u run_experiments.py
.venv/Scripts/python download_eval_model.py
.venv/Scripts/python -u evaluate.py
.venv/Scripts/python verify_results.py
.venv/Scripts/python build_report.py
tectonic ../output/experiment4/report.tex
```

`run_experiments.py` 顺序完成：

1. seed42 下，三模型各运行初始学习率 0.001、0.0005，共六组。
2. 每架构沿用验证集选出的学习率，分别以 seed43、44 重训，共六组。不以重复种子的结果再选测试模型。
3. 对 seed42 最优检查点，在全部 1014 条验证句上比较贪心和束宽4、长度惩罚 0/0.6/1.0，保存解码选择。

最多 60 轮，连续 10 轮验证 BLEU-4 不改善则停止，平手取较低 NLL。统一 batch128、dropout0.2、标签平滑0.1、AdamW、余弦学习率和梯度裁剪1。训练用 AMP，生成用 FP32。完整复现包含 12 次训练，需预留持续运行时间；逐轮进度实时输出，GPU 上依次运行以避免显存竞争。

提交包和 GitHub **均不包含权重**。已有 `metrics.json` 仅作为历史测量：如果缺少权重，程序自动保留历史记录并从头训练；有完整权重时，配置、数据、源码身份及 checkpoint 摘要全部匹配才跳过。同配置中断可从 `last.pt` 恢复。权重损坏、配置或源码改变时明确报错，应保留原结果并使用新的结果目录；不会误把历史指标当作训练完成。

默认重新运行会更新 `results/` 的本次测量，旧的逐轮记录存于相应 `record_archive/`。如需完整保留发布结果，可从一开始使用独立目录，并把它传递给后续命令：

```powershell
.venv/Scripts/python -u run_experiments.py --results-dir results_reproduced
.venv/Scripts/python evaluate.py --results-dir results_reproduced
.venv/Scripts/python verify_results.py --results-dir results_reproduced
.venv/Scripts/python build_report.py --results-dir results_reproduced --output-dir ../output/experiment4_reproduced
tectonic ../output/experiment4_reproduced/report.tex
```

若只想快速确认训练环境，可先运行一轮完整训练集和验证集：

```powershell
.venv/Scripts/python train.py --models transformer --lrs 0.001 --epochs 1 --patience 1 --results-dir smoke_results
```

单轮试跑不代表报告成绩。`verify_results.py` 与 `build_report.py` 校验完整三模型、三种子协议，不用于单模型试跑。所有数据工具支持 `--data-dir`；评估另支持 `--eval-model-dir`。修改训练预算时，请使用新结果目录。

## 结构与结果文件

| 文件 | 作用 |
|---|---|
| `models.py` | GRU、源注意力、手写 QKV 多头注意力/FFN/残差/LN/PE、贪心与束搜索 |
| `data.py` / `prepare_data.py` | 固定版本的官方划分、训练集 BPE、动态补齐和哈希核验 |
| `train.py` / `run_experiments.py` | 单组训练、断点恢复、完整受控实验与重复种子 |
| `inference.py` / `tune_decoding.py` | 共享生成逻辑、验证集解码选择 |
| `evaluate.py` / `verify_results.py` | 统一测试及独立结果核验 |
| `check_models.py` / `check_reproduction.py` | 模型功能核对、参考实现前向/梯度对照、无权重复现回归 |
| `results/runs/*/history.csv` | NLL、验证BLEU、梯度范数、裁剪比例、学习率和耗时 |
| `results/selection.json` / `decoding_selection.json` | 测试前冻结的候选、选择规则与身份记录 |
| `results/replicates/` / `seed_stability.json` | 额外种子的训练记录与验证均值、样本标准差 |
| `results/summary.json` / `*_test_predictions.json` | 最终五项指标、贪心对照、句长分组、逐句预测与F1 |
| `report_template.tex` / `report_content.tex` / `build_report.py` | 原始模板、正文及图表/报告构建 |

BERTScore 使用指定模型默认第18层、无IDF、无baseline rescaling、默认慢分词器，报告平均F1；仅将官方权重改为相同 revision 的本地路径。BLEU 为大小写敏感、13a分词的累计语料指标，最高阶分别1/2/4，范围0–100；ROUGE-L 为默认不词干化的逐句F1平均。生成在EOS结束，最多80词元。束搜索先按累计对数概率保留候选，最后施加长度惩罚，是有限宽的近似搜索。

训练时间与验证时间分开记录，GPU同步，不包括写盘。训练 NLL 含 dropout 且参数持续变化，验证 NLL 使用轮末固定权重。成对 bootstrap 的95%区间反映测试句子采样波动，不代替训练种子方差，也不是 BLEU 区间。

## 报告与提交

报告保留教师模板原始 preamble，不改字号、页边距或行距。构建需要 Tectonic 及其 TeX 包；`TeXGyreTermes.fontspec` 将模板字体映射到对应 OTF 文件。发布的 `report.pdf` 可直接阅读；源码构建默认输出在上一级 `output/experiment4/`。`report_analysis.json` 保存对发布样例的具体分析。

`build_submission.py` 在独立结果核验和 PDF 逐页检查后生成带 SHA-256 清单的提交包。提交包排除数据集、分词缓存、虚拟环境、所有训练权重和 BERTScore 权重。方法参考文献及局限见报告末页。
