# 作业四 · Multi30k 德英翻译

孟子阳，10245501476

[实验报告](report.pdf) · [课程仓库](https://github.com/Mengziyang111/contemporary-ai-experiment1/tree/main/experiment4) · [逐项分析](results/analysis.json)

实验比较五种编码器和解码器组合。三个基线各跑两档学习率，在种子 42 选定学习率之后用 43 和 44 复核。双向 GRU 和 Pre-LN 各做一次配对实验，共 14 次训练。原始划分为 29,000 / 1,014 / 1,000，训练集两种语言共用一个 8,000 词元 BPE。

## 测试表现

| 模型 | 参数量 | 贪心 BLEU-4 | 选定策略 | BLEU-1 | BLEU-2 | BLEU-4 | ROUGE-L | BERTScore F1 |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| GRU | 3,074,048 | 26.02 | 束宽 4，α=0 | 60.12 | 45.39 | 28.15 | 0.5731 | 0.8044 |
| GRU+Attention | 3,123,200 | 36.25 | 束宽 4，α=0 | 68.65 | 55.65 | 37.42 | 0.6648 | 0.8514 |
| Post-LN | 3,227,200 | 41.03 | 束宽 4，α=1 | 72.22 | 60.06 | 42.43 | 0.7034 | 0.8713 |
| BiGRU+Attention | 2,926,592 | 39.55 | 束宽 4，α=0.6 | 70.35 | 57.85 | 40.12 | 0.6868 | 0.8626 |
| Pre-LN | 3,227,200 | 40.19 | 束宽 4，α=1 | 71.07 | 58.72 | 41.15 | 0.6931 | 0.8633 |

架构对照使用贪心一列，种子 42、学习率 0.001、批大小 128、最多 60 轮，连续 10 轮不改善早停。最后一组指标使用各模型经验证集选定的解码策略。所有模型均从随机初始化训练。两个变体只跑一个种子，句级重采样不能估计重复训练的波动。

## 安装与快速核验

在解压目录或仓库的 `experiment4` 下运行。实测环境为 Windows、Python 3.13.9、RTX 4060 Laptop 8GB、PyTorch 2.7.1+cu126。其他平台请按本机环境安装相应 PyTorch，并使用对应的虚拟环境路径。

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python reproduce.py --verify-only
```

快速核验从固定版本的官方数据重建分词器，检查模型、恢复逻辑、14 份训练记录及选择规则，使用发布预测重算 BLEU、ROUGE-L、配对区间和分组统计，检查已保存的逐句 BERTScore F1 均值。首次需要联网获取 Multi30k。此模式无需模型权重，也不重新运行 DeBERTa。

## 从头复现

```powershell
.venv/Scripts/python -u reproduce.py
tectonic ../output/experiment4/reproduced/report.tex
```

第一条命令依次准备数据、执行功能检查、训练、验证选型、下载评估模型、测试、复算并生成图表和 LaTeX。评估模型权重约 1.62 GB。第二条命令使用 Tectonic 编译 PDF。模板原始导言区和字体映射分别见 `report_template.tex` 和 `TeXGyreTermes.fontspec`。跨硬件、库或系统负载时，分数和计时可能有变化。生成报告的定性分析会核对本次样例，原始输出不匹配时不会照搬已发布的错误描述。

完整复现默认写入 `results_reproduced/`，保留发布测量 `results/`。可传入 `--data-dir`、`--results-dir` 和 `--output-dir`。同一配置中断时可从本地 `last.pt` 恢复。仅当配置、源码、数据、最佳权重摘要和检查点内容一致时跳过。已有指标但没有权重的运行会归档历史记录并重训。若已有权重损坏或身份不符，请使用新的结果目录。

固定学习率消融要求五个模型都使用种子 42 和学习率 0.001。如果在其他环境中有基线改选 0.0005，程序将保留训练与评估结果，并在配对分析前停止，以免把学习率变化误算为架构收益。等时表中若某个时间点还没有完整训练轮次，用短横线表示缺测。

## 单独复现两个变体

已有发布基线时，可仅训练新增的两个模型。以下命令更新本地 `results/variants/`、分析与核验文件。默认的完整复现命令适合需要保留所有原文件的情况。

```powershell
.venv/Scripts/python prepare_data.py
.venv/Scripts/python check_variants.py
.venv/Scripts/python -u train_variants.py
.venv/Scripts/python download_eval_model.py
.venv/Scripts/python -u evaluate_variants.py
.venv/Scripts/python analyze_results.py
.venv/Scripts/python verify_results.py
```

双向编码器每向 128 维，按层拼接两个方向的终态后初始化单向解码器。相对单向注意力 GRU，参数少 6.30%。Pre-LN 把归一化移至残差分支输入，保留最后的 LayerNorm，初始张量与 Post-LN 逐项相同。变体使用同一训练循环并在单独的进程中切换工厂，额外记录变体文件的摘要。主实验的原始训练代码和哈希保留在包内。

## 指标与结果文件

- `results/selection.json`、`decoding_selection.json` 记录验证集检查点、学习率与解码选择。每轮用完整验证集的贪心 BLEU-4 选权重，同分取较低 NLL。验证阶段比较贪心及束宽 4 搭配指数 0、0.6、1。有限束按原始对数概率保留候选，最终做长度归一化，遇 EOS 结束，上限 80 词元。
- `results/runs/` 下有逐轮 NLL、BLEU、梯度、裁剪比例和计时。`replicates/`、`seed_stability.json` 保存三基线额外种子及验证均值、样本标准差。`variants/` 保存两变体的同格式记录。
- `results/summary.json`、`results/variants/summary.json` 保存五项测试指标及按句长分组的 BLEU。每个模型均保留选定解码与贪心解码的 1,000 条逐句结果，索引对应原始测试顺序。
- BLEU 为大小写敏感、13a 分词、指数平滑的累计语料 BLEU，最高阶数 1/2/4。ROUGE-L 使用不做词干化的逐句 F1 平均。BERTScore 使用指定的 microsoft/deberta-large-mnli，默认第 18 层、无 IDF、无基线重缩放、默认慢分词器，取平均 F1。
- `analyze_results.py` 对等时预算只计完整训练轮次，排除验证和写盘。词面召回按训练英文词频分档，句内对参考和预测中每个词的计数取较小值，再按词次汇总。改写分析仅统计文本变化的句子，F1 差值绝对值不超过 0.00001 记为持平。
- `results/analysis.json` 中的 BLEU 差值使用种子 2026 和 2,000 组成对重采样。各次均从完整语料统计量重算 BLEU。主结果中的 ROUGE-L 和 BERTScore 区间使用逐句 F1 差值。此前版本已经评估过原三模型的测试集。
- `build_submission.py` 供发布时使用，需明确指定已逐页核查的报告目录。提交包按 SHA-256 清单校验，排除数据集、分词缓存、所有权重和虚拟环境。
