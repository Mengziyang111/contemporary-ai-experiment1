# 作业四 · Multi30k 德英翻译

孟子阳，10245501476

[实验报告](report.pdf) · [课程仓库](https://github.com/Mengziyang111/contemporary-ai-experiment1/tree/main/experiment4)

实验比较五种编码器和解码器组合。三个基线各跑两档学习率，在种子 42 选定学习率之后用 43 和 44 复核。双向 GRU 和 Pre-LN 同样使用 42、43、44 三个种子。共 18 次主实验和 2 次固定 20 轮的预热对照。原始划分为 29,000 / 1,014 / 1,000，训练集两种语言共用一个 8,000 词元 BPE。

## 测试表现

| 模型 | 参数量 | 贪心 BLEU-4 | 选定策略 | BLEU-1 | BLEU-2 | BLEU-4 | ROUGE-L | BERTScore F1 |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| GRU | 3,074,048 | 26.02 | 束宽 4，α=0 | 60.12 | 45.39 | 28.15 | 0.5731 | 0.8044 |
| GRU+Attention | 3,123,200 | 36.25 | 束宽 4，α=0 | 68.65 | 55.65 | 37.42 | 0.6648 | 0.8514 |
| Post-LN | 3,227,200 | 41.03 | 束宽 4，α=1 | 72.22 | 60.06 | 42.43 | 0.7034 | 0.8713 |
| BiGRU+Attention | 2,926,592 | 39.55 | 束宽 4，α=0.6 | 70.35 | 57.85 | 40.12 | 0.6868 | 0.8626 |
| Pre-LN | 3,227,200 | 40.19 | 束宽 4，α=1 | 71.07 | 58.72 | 41.15 | 0.6931 | 0.8633 |

架构对照使用贪心一列，种子 42、学习率 0.001、批大小 128、最多 60 轮，连续 10 轮不改善早停。最后一组指标使用各模型经验证集选定的解码策略。所有模型均从随机初始化训练。五模型在验证集上报告三个种子的最佳分数和样本标准差。测试集仅使用种子 42 的权重。新增的种子、预热与束宽实验均不改变原来选定的测试策略。

## 补充实验结果

| 模型 | 三种子最佳验证 BLEU-4 均值 ± 样本标准差 | 束宽 2 | 束宽 4 | 束宽 8 |
|---|---:|---:|---:|---:|
| GRU | 25.38 ± 0.44 | 26.01 | 26.72 | 27.40 |
| GRU+Attention | 37.45 ± 0.46 | 38.12 | 39.00 | 39.64 |
| BiGRU+Attention | 39.52 ± 0.18 | 40.49 | 41.03 | 41.06 |
| Post-LN | 41.98 ± 0.47 | 42.35 | 42.68 | 42.53 |
| Pre-LN | 41.53 ± 0.66 | 41.16 | 41.61 | 41.64 |

均值列使用贪心解码。后三列固定种子 42、长度惩罚 0.6，在全部 1,014 个验证句上计算。双向编码在三个种子下均领先单向注意力 GRU。两种归一化方式的排序随种子变化。

种子 42 下，前三轮预热使 Post-LN 和 Pre-LN 前 20 轮的最佳验证 BLEU-4 分别变化 +0.48 和 +0.07。这组短程实验不能说明训练结束后的收益。

## 注意力对齐与多种子集成

这两项实验只重放验证集，沿用已有权重，不改动测试选择。报告、训练记录、逐句输出和图表通过同一份清单核验。报告沿用课程原模板的标题区、章节名、字体和字号，共 8 页。

| 模型 | 学得的注意力 | 有效位置等权 | 循环错移半句 | 原始与错移后的重复句数 |
|---|---:|---:|---:|---:|
| GRU+Attention | 37.19 | 5.06 | 0.72 | 0 → 448 |
| BiGRU+Attention | 39.54 | 4.55 | 1.47 | 0 → 220 |

- 表中分数为全部 1,014 句验证集的贪心 BLEU-4，种子 42。错移时按句将当前步的权重循环右移有效长度的一半（向下取整），源端 BOS 和 EOS 参与，PAD 仍为零。编码器输出、初始状态和投影层保持原样。错移保留给定前缀下的权重取值，后续前缀会随译文改变。
- 重复句指按空白切词、区分大小写时，至少有一个词连续出现三次的句子。单向模型平均输出从 12.27 词增至 56.15 词。错移后输出变长本身也会增加重复机会。这是对已训练网络的推断干预，与另训无注意力模型的对照回答不同问题。
- 三个 Post-LN 单体使用种子 42、43、44 各自的验证最优轮次。在共同译文前缀下，每个模型先屏蔽 PAD、BOS，再做 softmax，对三个概率向量取算术平均，贪心生成至 EOS 或 80 步。参数总数为 9,681,600。验证 BLEU-4 为 43.14，相对单体均值提高 1.17 分，相对最好单体提高 0.63 分，后者的配对 95% 区间为 [−0.07, 1.33]。同一验证集已用于选轮，不能据此断言在独立测试集上同样获益。
- 固定贪心解码，测试集上 GRU 加入注意力提高 10.23 分 [8.95, 11.36]，Post-LN 相对 BiGRU+Attention 提高 1.48 分 [0.48, 2.47]。固定 α=0.6 时，束宽从 4 扩至 8，验证集上的单向注意力 GRU 提高 0.64 分 [0.16, 0.98]，Post-LN 变化 −0.14 分 [−0.49, 0.16]。区间按句配对，全部比较均使用未经舍入的分数计算。

## 安装与快速核验

解压后进入与 `report.pdf` 同级的目录。源码、实验记录和图表位于 `code/`。从 GitHub 克隆时进入 `experiment4/`，源码与 README 同级。以下 PowerShell 命令自动识别这两种布局。实测环境为 Windows、Python 3.13.9、RTX 4060 Laptop 8GB、PyTorch 2.7.1+cu126。其他平台请按本机环境安装相应 PyTorch，并使用对应的虚拟环境路径。

```powershell
$src = if (Test-Path ./code/reproduce.py) { "./code" } else { "." }
python -m venv .venv
.venv/Scripts/python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python "$src/reproduce.py" --verify-only
```

快速核验从固定版本的官方数据重建分词器，检查模型、恢复逻辑、20 份训练记录及选择规则、预热时的逐轮学习率、五模型各三种束宽的验证集 BLEU-4，复算十组新验证输出和配对区间，使用发布预测重算 BLEU、ROUGE-L、配对区间和分组统计，检查已保存的逐句 BERTScore F1 均值。本地没有数据时需要联网获取 Multi30k。此模式无需模型权重，也不重新运行 DeBERTa。

### 无法访问 Hugging Face 时

安装依赖后，可在能联网的设备上取回以下原始文件。传输时请保留原始字节，避免转换换行符。

1. 快速核验只需 [Multi30k 固定版本](https://huggingface.co/datasets/bentrevett/multi30k/tree/4589883f3d09d4ef6361784e03f0ead219836469) 的 `train.jsonl`、`val.jsonl` 和 `test.jsonl`。放入源码目录的 `data/`，或在复现命令后加 `--data-dir 数据所在目录`。程序校验文件摘要、原始划分和重建的分词器。
2. 完整测试还需要 [DeBERTa 固定版本](https://huggingface.co/microsoft/deberta-large-mnli/tree/7296194b9009373def4f7c5dad292651e4b5cf4e) 的 `config.json`、`tokenizer_config.json`、`vocab.json`、`merges.txt` 和 `pytorch_model.bin`。放入源码目录的 `cache/deberta-large-mnli/`。五个文件齐全时直接校验本地内容，跳过下载。
3. 使用上面的快速核验命令或下方完整命令。压缩包不含数据或权重。编译报告另需可用的 Tectonic 资源与中文字体。

## 从头复现

```powershell
$src = if (Test-Path ./code/reproduce.py) { "./code" } else { "." }
.venv/Scripts/python -u "$src/reproduce.py" --output-dir ./reproduced_report
Push-Location ./reproduced_report
tectonic report.tex
Pop-Location
```

第一条命令依次准备数据、执行功能检查、训练、验证选型、下载评估模型、测试、复算并生成图表和 LaTeX。评估模型权重约 1.62 GB。第二条命令使用 Tectonic 编译 PDF。完整课程模板和字体映射分别见 `report_template.tex` 和 `TeXGyreTermes.fontspec`。跨硬件、库或系统负载时，分数和计时可能有变化。生成报告的定性分析会核对本次样例，原始输出不匹配时不会照搬已发布的错误描述。

完整复现默认写入 `results_reproduced/`，保留发布测量 `results/`。可传入 `--data-dir`、`--results-dir` 和 `--output-dir`。同一配置中断时可从本地 `last.pt` 恢复。仅当配置、源码、数据、最佳权重摘要和检查点内容一致时跳过。已有指标但没有权重的运行会归档历史记录并重训。若已有权重损坏或身份不符，请使用新的结果目录。

固定学习率消融要求五个模型都使用种子 42 和学习率 0.001。如果在其他环境中有基线改选 0.0005，程序将保留训练与评估结果，并在配对分析前停止，以免把学习率变化误算为架构收益。等时表中若某个时间点还没有完整训练轮次，用短横线表示缺测。

## 实验设计与记录位置

以下路径相对源码目录。全部复现流程由 `reproduce.py` 串联，保留的发布记录可用于快速核验。

| 对照 | 固定条件 | 输出 |
|---|---|---|
| `repeat_variants.py` | 双向 GRU 与 Pre-LN 各补种子 43、44，学习率 0.001，最多 60 轮，连续 10 轮无改善停止 | `results/variants/replicates/` 和 `results/five_model_stability.json` |
| `warmup.py` | 两种 Transformer 均用种子 42。前三轮学习率 0.0001、0.00055、0.001，第 4 轮起恢复原 60 轮余弦曲线的同轮值。对照均取前 20 轮 | `results/warmup/` |
| `beam_width.py` | 使用原验证最优权重，固定长度惩罚 0.6，比较束宽 2、4、8。束宽 4 必须匹配原验证记录 | `results/beam_width.json`，含逐句预测 |
| `validation_probes.py` | 单向和双向注意力 GRU 各三种推断条件，三个 Post-LN 单体与等权集成。重放前核对检查点和数据，五个单体须匹配原记录 | `results/validation_probes.json`，含 10,140 条验证预测 |
| `check_probes.py` | 检查奇偶长度、PAD 屏蔽、混批不变性、概率平均及成员相同的集成 | 无需真实数据或权重 |
| 同句翻译 | 五个模型均用贪心解码，读取测试集索引 0，保留原始参考文本 | `results/` 与 `results/variants/` 下的 `*_greedy_test_predictions.json` |

补充实验只比较质量。部分束宽评估与补训共用 GPU，其耗时不作为速度对照。报告的时间比较仅取原种子 42 主实验。

双向编码器每向 128 维，按层拼接两个方向的终态后初始化单向解码器。相对单向注意力 GRU，参数少 6.30%。Pre-LN 把归一化移至残差分支输入，保留最后的 LayerNorm，初始张量与 Post-LN 逐项相同。变体使用同一训练循环并在单独的进程中切换工厂，额外记录变体文件的摘要。主实验的原始训练代码和哈希保留在包内。

## 指标与结果文件

- `results/selection.json`、`decoding_selection.json` 记录验证集检查点、学习率与解码选择。每轮用完整验证集的贪心 BLEU-4 选权重，同分取较低 NLL。验证阶段比较贪心及束宽 4 搭配指数 0、0.6、1。有限束按原始对数概率保留候选，最终做长度归一化，遇 EOS 结束，上限 80 词元。
- `results/runs/` 下有逐轮 NLL、BLEU、梯度、裁剪比例和计时。`replicates/`、`seed_stability.json` 保存三基线额外种子及验证均值、样本标准差。`variants/` 保存两变体的同格式记录。
- `results/summary.json`、`results/variants/summary.json` 保存五项测试指标及按句长分组的 BLEU。每个模型均保留选定解码与贪心解码的 1,000 条逐句结果，索引对应原始测试顺序。
- BLEU 为大小写敏感、13a 分词、指数平滑的累计语料 BLEU，最高阶数 1/2/4。ROUGE-L 使用不做词干化的逐句 F1 平均。BERTScore 使用指定的 microsoft/deberta-large-mnli，默认第 18 层、无 IDF、无基线重缩放、默认慢分词器，取平均 F1。
- `analyze_results.py` 对等时预算只计完整训练轮次，排除验证和写盘。词面召回按训练英文词频分档，句内对参考和预测中每个词的计数取较小值，再按词次汇总。改写分析仅统计文本变化的句子，F1 差值绝对值不超过 0.00001 记为持平。
- `results/analysis.json` 中的 `width8_minus4_valid` 记录五个模型固定长度惩罚的束宽差值，`paired_corpus_bleu4` 同时注明贪心与选定解码的比较。
- `results/analysis.json` 中的 BLEU 差值使用种子 2026 和 2,000 组成对重采样。各次均从完整语料统计量重算 BLEU。主结果中的 ROUGE-L 和 BERTScore 区间使用逐句 F1 差值。补充实验前已经评估过五模型的测试集。
- `build_submission.py` 供发布时使用，需明确指定已逐页核查的报告目录。提交包按 SHA-256 清单校验，排除数据集、分词缓存、所有权重和虚拟环境。
