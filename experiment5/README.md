# 实验五 · 多模态情感分析

孟子阳　10245501476　|　[实验报告](report.pdf)　|　[511 条预测](results/test_without_label.txt)　|　[GitHub 目录](https://github.com/Mengziyang111/contemporary-ai-experiment1/tree/main/experiment5)

给一条推文和一张图片，预测作者的情感。最终提交采用冻结编码器与乘积核岭回归。在 4,000 条有标签样本上，三次按内容分组的五折验证平均准确率为 **78.25%**，宏 F1 为 **67.94%**，中性 F1 为 **44.78%**。隐藏测试集没有公开真值。

## 验证结果

| 验证方法 | 准确率 | 宏 F1 | 中性 F1 |
| --- | ---: | ---: | ---: |
| 原方案，训练折内选概率融合规则 | 76.57% | 65.64% | 41.48% |
| CLIP 图文向量拼接 | 75.92% | 63.11% | 36.23% |
| 同输入、线性核 | 73.56% | 63.70% | 40.30% |
| 同输入、加法核 | 78.10% | 67.68% | 44.12% |
| **同输入、乘积核** | **78.25%** | **67.94%** | **44.78%** |
| 同一乘积核模型只给文本 | 68.72% | 58.85% | 33.98% |
| 同一乘积核模型只给图片 | 71.58% | 62.30% | 42.17% |
| 仅文本重新训练 | 72.49% | 61.63% | 38.31% |
| 仅图片重新训练 | 73.46% | 62.97% | 40.54% |

同一模型只给一路时，验证阶段完全移除另一路，保留图文联合训练时的系数、均值和先验修正，剩余相似度权重设为 1。单路重训会重新求解系数。直接移除和重训的差距说明，突然丢失输入本身也会带来损失。

### 如何选模型

1. 训练集有 1,193 条负面、419 条中性、2,388 条正面。保留原标签。依据忽略大小写的清洗文本或相同 JPEG 合并为 3,810 组，空泛文本用原文比较。补充缩略图和宽高比检查后新增 13 对近似图片，最终有 3,799 组，内外层均保持各组完整。
2. 在之前的三个分组划分上比较 [80 组配置](development.json)。增加 SigLIP 2 的成本门槛记录在 [fa7bc47](https://github.com/Mengziyang111/contemporary-ai-experiment1/commit/fa7bc47)。以 0.6 倍准确率加 0.4 倍宏 F1 作为自定综合分。开发划分只用于选型。
3. 在 [1d8332e](https://github.com/Mengziyang111/contemporary-ai-experiment1/commit/1d8332e) 固定候选和[切换条件](protocol.md)。文本使用 Twitter-RoBERTa、CLIP 和 SigLIP 2。图像使用 CLIP 中心裁切与镜像的合并表示、SigLIP 2 整图向量及图块均值。各表示按训练折中心化并归一化，再在模态内对余弦相似度取均值。图像权重为 0.6，径向核系数为 2，岭系数为 0.2，类别先验修正指数为 0.25。
4. 采用新的分组和种子 31415、27182、16180。原方案每个外折在训练端重新做四折选参，候选保持锁定。先合并每个种子的 4,000 条外层预测，再对三个种子的分数取平均。每次准确率和宏 F1 均不下降，平均中性 F1 不下降，综合分至少提高 0.30 个百分点，才切换到乘积核。所有判断使用未舍入值。
5. 三次验证分别净增 61、65、76 条正确预测，综合分平均提高 1.93 个百分点，满足所有[切换条件](results/confirmation/decision.json)。最终模型用 4,000 条样本重新拟合，511 条预测按原始文件顺序输出，负面 169 条、中性 40 条、正面 302 条。GUID 只用于配对和核对顺序。

### 怎么理解结果

- 乘积核方案相对原方案的准确率差为 +1.68 个百分点，按内容组共同重采样 2,000 次，配对 95% 区间为 [+0.90, +2.53]。两者的输入特征也不同。同输入下，乘积核相对加法核的差为 +0.15 个百分点，区间为 [−0.24, +0.54]。这些区间只反映固定预测的抽样变化。开发与复核共享同一批样本。
- 每折先按只给文本时最高分和第二高分之差分四组。分差最小的四分之一里，加入图像后平均纠正 323 条、引错约 93 条。分差最大的四分之一里，两项分别为 29 条和 9 条。详见[分组图](figures/ambiguity.png)。
- 折内打乱图片后平均准确率降至 62.64%。事后再按折和真实情感分层，整行置换三种图像特征 200 次，准确率反而为 79.79%。原配对平均有 478 条在两路单独判断时都出错，分层重排后的期望约为 398 条。该诊断依赖真值，不能用于预测或选择模型。[置换记录](results/confirmation/pairing.json)保存每次的混淆矩阵及原位条数。
- 有 6 对记录的清洗文本和 JPEG 完全相同而标签不同。还有 41 条记录清洗后只剩三种跨折占位符。仅在计分时排除上述 53 条后，准确率差仍为 +1.68 个百分点。见[固定预测的子集分析](results/confirmation/diagnostics.json)。

## 复现指南

命令均在实验五目录内运行。GitHub 下载后进入 `experiment5/`，从作业包解压后直接进入同名目录。测试预测位于 [results/test_without_label.txt](results/test_without_label.txt)，提交包根目录再附一份相同文件。数据使用课程原始 `project5.zip`，不必解压。程序直接读取清单中的 4,000 条带标签记录和 511 条待预测记录。

### 只核对已提交的结果

以下两条命令只用 Python 3.11 及以上标准库，无需安装依赖或联网。第一条只读发布结果。第二条还读取原始压缩包，检查数据指纹、训练真值、文本与文件精确分组，逐字节确认预测文件只替换了 `null`。

```powershell
python -S verify.py
$data = "D:\course\project5.zip"
python -S verify.py --archive "$data"
```

它从内层概率重算 31 套、每套 180 个融合候选，检查每次内外折分组、开发筛选、原融合模型与新候选的验证结果、缺失模态、分组纠错数、最终部署规则和 511 条预测。缩略图新边在这里根据已存记录合并。要从图片重建全部边、从特征重拟合核模型并重算配对区间和置换诊断，运行下文的完整流程。

### 安装与完整运行

实测 Windows 11、Python 3.13.9、PyTorch 2.7.1+cu126、RTX 4060 Laptop 8 GB。安装版本在 [requirements.txt](requirements.txt) 中。下面给出 PowerShell 命令。请将 `$data` 改为实际路径。

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
& $py -m pip install -r requirements.txt
$data = "D:\course\project5.zip"
& $py -u reproduce.py "$data" --device cuda --out reproduced
```

若使用 CPU，把 PyTorch 安装命令的索引换成 `https://download.pytorch.org/whl/cpu`，再将运行命令改成 `--device cpu`。在 Linux 或 macOS 使用相应 Python 可执行文件与兼容的 PyTorch 安装方式。CPU 编码较慢，跨设备时浮点分数和个别标签可能有差异。默认核验结果后打印逐文件差异和标签变化数，严格字节比较可追加 `--exact`。不要使用 `python -O` 关闭断言。

完整流程会做 22 项小样测试，检查权重摘要并提取特征，为六组不同划分分别训练基线，以后三个划分复核候选，重拟合全量模型，再执行两种核验。

`verify_full.py` 用 7,998,000 对缩略图的全距离检查加速筛选，另用 scikit-learn 的 `KernelRidge` 和拼接向量重算每个外层折的分数，包括同一组系数下只输入一路的分数。它还用每条记录在内容组抽样中的权重重算 2,000 次配对区间。

### 复现环境和精度

表格和提交标签采用上面的 CUDA 全流程。三个冻结编码器输出按 FP32 保存，不使用 AMP。测试机器为 Windows 11，驱动 617.71，cuDNN 9.7.1。矩阵乘法禁用 TF32，cuDNN 允许 TF32，关闭自动测速。三个编码脚本都设置确定性运算。相同设备、实现版本与输入是严格逐字节比较的前提。

在两批固定训练图片上保持像素、排列、批量、模型和矩阵乘法设置不变，只关闭 cuDNN 的 TF32。CLIP 中心视图的归一化向量相对 CPU 的最大绝对差，首批 48 张由 0.00420 降至 0.00000057，包含一条较大差异的另一批由 0.07215 降至 0.00000048。后一批特意用于排查问题。在全部 4,511 条记录中，CLIP 中心视图在两种设备间的余弦相似度中位数为 0.9999994，最低值为 0.9862。该诊断未改变训练、选参或提交。使用装好权重的同类显卡可单独运行以下命令。

```powershell
& $py precision_probe.py "$data" --cache cache --out probe.json
```

[设备核对记录](device_check.json)提供三种运行的缓存摘要、决策、类别计数、预测差异和训练图片检查结果。探针中 `cache_max_abs` 对照的是首次混合提取的缓存。用其他缓存运行时，该字段会随之变化。特征文件名固定为 `features.npz`、`uncropped.npz`、`siglip2.npz`。`--out` 只分离结果目录，对照不同设备时应分别解压到新目录。缓存签名检查原始数据、提取脚本和样本顺序，未强制限定计算硬件。

### 跨设备复核

[37b2e6f](https://github.com/Mengziyang111/contemporary-ai-experiment1/commit/37b2e6f) 记录了本次比较使用的设备路径。下表的标签差异都以正式 CUDA 运行作参照。每种路径重做基础分类器选择、外层预测与最终拟合。

| 特征提取方式 | 乘积核准确率 | 宏 F1 | 中性 F1 | 12,000 次验证判断中有差异 | 511 条提交预测中有差异 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全部 CUDA，正式结果 | 78.25% | 67.94% | 44.78% | 0 | 0 |
| 首轮混合设备 | 78.26% | 67.96% | 44.85% | 3 | 0 |
| 全部 CPU | 78.26% | 67.98% | 44.93% | 10 | 0 |

首轮沿用 CUDA 提取的基础特征，在 CPU 上提取 CLIP 补边视图和 SigLIP 2 表示。三种路径全部达到预定切换条件，均采用同一套核参数。标签一致不代表原始回归分数完全相同。验证判断数为 4,000 条乘以三次划分。

### 离线权重与复用

- 首次运行会从 Hugging Face 下载固定版本的公开文件。三个模型的权重文件合计约 2.61 GB。可通过 `$env:EXP5_WEIGHTS` 指定已存在的权重根目录，或通过 `$env:HF_ENDPOINT` 指定可访问的 Hugging Face 兼容站点。各文件是否可用由清单中的字节数和摘要共同判定。项目不会上传图文数据。
- 无法联网时，在可联网的机器上运行 `python fetch.py --include-siglip`，把整个 `weights/` 目录复制到当前实验目录。也可以按照 [models.json](models.json) 和 [siglip2.json](siglip2.json) 的 `repository`、`revision` 和 `files` 手工放置文件。缓存目录名分别为 `tweet`、`clip` 和 `siglip2`。不要将已下载的 HTML 错误页当作模型参数。
- `--reuse-features` 要求已有顺序与指纹一致的 `cache/*.npz`。`--frozen` 先逐条核对分组和折号，再复用发布的内层概率、选参及元分类器，仍会重新拟合外层分类头和核模型。仅重新生成测试文件时使用 `--frozen --predict-only`。不同命令使用不同输出目录，避免混入旧文件。

```powershell
& $py reproduce.py "$data" --reuse-features --frozen --out fixed
& $py run.py "$data" --frozen --predict-only --out prediction
Get-FileHash .\results\test_without_label.txt, .\prediction\test_without_label.txt
& $py verify_full.py "$data" --out reproduced
```

运行时，若只提示推文模型的 `roberta.pooler.dense.weight` 和 `bias` 未使用，这是当前分类器构造时关闭了池化层。程序用末层首词元和分类头。若提示其他权重缺失，请先核查模型目录、版本和文件摘要。

### 复查开发阶段筛选

最终实验复用事先锁定的候选。若要单独复查 [development.json](development.json) 中的 80 组配置，在完成主流程后执行以下命令。原始开发阶段沿用首次实验的 GPU 基础特征，补边和 SigLIP 2 使用 CPU，外层折号来自原 42、137、2027 三次分组。输出不写回最终选择。

```powershell
& $py fetch.py --include-siglip
& $py uncropped.py "$data" --device cpu --out cache/dev-full.npz
& $py siglip_features.py "$data" --device cpu --out cache/dev-sig.npz
& $py feature_screen.py --full cache/dev-full.npz --sig cache/dev-sig.npz --out screen.json
```

## 文件结构

```text
README.md、requirements.txt                说明与实测依赖
report.pdf、report.tex、figures/            原模板报告及图表
TeXGyreTermes.fontspec、plots.py            字体映射与绘图脚本
models.json、siglip2.json、fetch.py         预训练文件版本、摘要、断点下载
dataset.py、visual_groups.py               清单读取、清洗、查重与分组
encode.py、uncropped.py、siglip_features.py  冻结表示提取
protocol.md、feature_screen.py、development.json   选择规则、开发筛选与记录
fusion.py、nested_heads.py                 折内拟合、内层选参和基础分类器
compare.py、gate_models.py                 门控、元分类器和原版消融
kernels.py、confirm.py                     核岭回归、复核协议和部署
stability.py、analyze.py                   历史复核与按折诊断
run.py、reproduce.py                       训练预测与端到端复现
diagnostics.py、pairing.py                 标签冲突、子集复算和类内图像置换
precision_probe.py、device_check.json       设备精度对照及跨设备复核记录
checks.py、verify.py、verify_full.py         单元测试、离线核对和独立重算
results/
  split.csv、oof.csv、selection.json       种子 42 的分组、内层折外概率和选参
  validation.csv、evaluation.json          逐条验证预测、整体及逐折分数
  analysis.json、stability.json            诊断、原方案选择与复核
  seed137/、seed2027/                     两次历史复核
  confirmation/
    grouping.json、groups.csv             近重复新边、内容组和裁切面积比例
    seed31415/、seed27182/、seed16180/     各自基线六文件和以下两个文件
      kernel_oof.csv                     折外类别、原始回归分数、单路分数
      kernel.json                        消融、错配、按折和按分差诊断
    diagnostics.json                     内容冲突、占位文本重叠及子集计分
    pairing.json                         配对敏感度、逐次混淆矩阵和共同错误
    decision.json                        切换判据、指标均值和配对区间
  reference_scores.csv                   原方案的全量训练输出
  test_scores.csv、test_without_label.txt 最终分数与提交标签
```

- `inner_i=-1` 代表这一条属于第 i 个外层验证折，不能参与其内层选参。折号从零开始。`full` 是全部 4,000 条的重拟合。前三组中的 `stability.json` 只记录历史选择。最后决定看 [confirmation/decision.json](results/confirmation/decision.json) 的 `deployed`。矩阵行是真值、列是预测，负面、中性、正面依次排列。
- `selection.json` 中每个分类头的 `C` 记录内层最佳值。外层的原文与清洗文本共用 `clean_cls` 选出的正则参数，中心裁切与镜像增强共用 `views` 选出的参数。两组对照各自只改变输入。
- `keep_text` 只给文本，`keep_image` 只给图像，保留完整模型的同一组回归系数。`refit_text` 与 `refit_image` 分别重训。`raw_*` 为先验修正前的分数。核回归输出不一定落在 0 到 1，按分数最大项选类。`comparison.paired_95` 两行是下、上界，比较方向为乘积核减所列对照，四列为准确率、宏 F1、中性 F1 和综合分差，单位均为比例。
- 只读报告不需要 TeX。用带有 Fandol 宋体与 TeX Gyre Termes 的环境运行 `tectonic report.tex` 可重新编译。[plots.py](plots.py) 读取结果重画两张图，命令为 `python plots.py --results results --out reproduced_figures --fonts 字体目录`。该目录应有 `FandolSong-Regular.otf` 与 `texgyretermes-regular.otf`。

## 参考仓库与论文

- [OpenAI CLIP](https://github.com/openai/CLIP) 和 [CLIP ViT-B/32 权重](https://huggingface.co/openai/clip-vit-base-patch32) 提供图文编码方案和模型参数。对应 Radford 等的 [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html)，ICML 2021。
- [Cardiff NLP 推文情感模型](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) 提供英文推文表示和三类情感分数。参考 Barbieri 等的 [TweetEval](https://aclanthology.org/2020.findings-emnlp.148/) 和 Camacho-Collados 等的 [TweetNLP](https://aclanthology.org/2022.emnlp-demos.5/)，用于理解任务、推文规范化与模型来源。
- [Transformers 4.57.3](https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models) 用于加载 CLIP、RoBERTa、SigLIP 2 与分词器。[scikit-learn](https://github.com/scikit-learn/scikit-learn) 用于分层分组划分、TF-IDF、逻辑回归及独立核回归复算。分组查重、熵门控、选参流程、错配对照及提交文件核验在本目录中实现。
- 另一组图文表示取自 [Google SigLIP 2 Base/16](https://huggingface.co/google/siglip2-base-patch16-224)。参考 Tschannen 等的 [SigLIP 2](https://arxiv.org/abs/2502.14786)，使用文本池化、整图池化和图块平均三种表示。
- 核岭回归的对偶求解参考 Saunders、Gammerman 与 Vovk 的 [Ridge Regression Learning Algorithm in Dual Variables](https://eprints.soton.ac.uk/258942/1/Dualrr_ICML98.pdf)，ICML 1998。本实验对去除类别先验后的三列目标同时求解，使用按模态加权的径向核。
