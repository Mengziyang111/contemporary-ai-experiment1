# 实验五 · 多模态情感分析

孟子阳　10245501476　|　[7 页报告](report.pdf)　|　[测试预测](results/test_without_label.txt)　|　[GitHub 目录](https://github.com/Mengziyang111/contemporary-ai-experiment1/tree/main/experiment5)

给定一条英文短文本和一张配图，预测 `negative`、`neutral` 或 `positive`。实验先问图片能纠正哪些文本错误，再检验按置信度分配图像权重是否优于固定加权。

## 三次分组五折的结果

每次按内容分组，对 4,000 条带标签数据做外层五折验证，每折留出 800 条，训练端独立做四折选参。种子 42 用于探索，种子 137 和 2027 用于复核预先指定的候选。每次先合并本次的 4,000 条验证预测，再按两次新增划分等权平均。三次划分使用相同样本，不能把 12,000 条预测当成 12,000 条独立记录。

| 方法 | 准确率 | 宏 F1 | 中性 F1 |
| --- | ---: | ---: | ---: |
| 仅文本，保留原修正 | 71.38% | 61.09% | 37.43% |
| 仅图像，保留原修正 | 72.73% | 62.51% | 40.47% |
| **原融合方案** | **76.29%** | **65.06%** | **40.21%** |
| 固定加权 | 76.63% | 65.24% | 40.30% |
| 双置信度门控 | 76.88% | 65.53% | 40.54% |
| MLP 门控 | 76.93% | 65.30% | 39.88% |
| 三类逻辑回归堆叠 | 77.46% | 65.47% | 39.49% |
| 均衡加权回归 | 72.53% | 64.99% | 43.29% |
| 两阶段回归 | 74.90% | 66.01% | 44.14% |

- 两个新种子下，原融合方案分别比仅文本多答对 227 条和 166 条。堆叠又分别比原融合方案多答对 42 和 52 条。按 3,810 个连通分量共同配对抽样 2,000 次，后者的平均准确率提升为 1.175 个百分点，95% 区间为 [0.74, 1.62]。
- [第三轮方案](protocol.md)只考察无权重三类堆叠能否替换原融合方案。候选在两次新增划分上的中性 F1 都下降，平均降低 0.714 个百分点。配对区间跨零，尚不能认定它稳定损害中性表现，但未达到事先设置的点估计门槛。提交保留原方案，种子 42 不参与此次判定。
- 全量训练用四折选参，最终为 α=0.7、β=0.45 的文本熵门控。511 条测试预测为负面 147 条、中性 26 条、正面 338 条，标签与上一版逐字节一致。没有公开的测试真值。
- [实验报告](report.pdf)套用实验四的课程模板，共 7 页。LaTeX 源码和两张统计图在本目录。若需重新排版，在具备 CTeX、Fandol 和 TeX Gyre Termes 的环境运行 `tectonic report.tex`。同目录的字体映射文件指定模板要求的 TeX Gyre Termes 字体文件。运行模型无需 TeX 环境。

## 文件结构

在仓库 `experiment5/` 或提交包解压后包含 `run.py` 的目录操作。压缩包根目录的 `test_without_label.txt` 与 `results/` 内的同名文件逐字节一致，便于直接取用。GitHub 的 `submission/` 提供整包下载。

```text
README.md             操作说明、结果及来源
report.pdf            七页实验报告
report.tex / TeXGyreTermes.fontspec / figures/   原模板填写稿、字体映射和统计图
requirements.txt      依赖与实测版本
models.json           公开模型版本、文件大小和校验摘要
protocol.md           五折方案与模型切换规则
dataset.py            读取 ZIP、清洗文本、分组、按模板写入标签
fetch.py / encode.py  预训练权重校验、冻结编码器、特征缓存
fusion.py             折内变换、分类头、概率组合和指标
nested_heads.py       外层划分、训练折内交叉验证、头模型重拟合
compare.py            门控、候选选择、单模态和特征删除对照
gate_models.py        MLP、三类回归、均衡加权和两阶段回归
run.py                拟合、验证及测试预测
stability.py          跨种子的配对区间、切换判定与均值
analyze.py            分组自助抽样、熵切片和图像置换
checks.py             14 项单元测试
verify.py             只用标准库独立验算已发布结果
reproduce.py          一键执行、核验、逐文件比对结果
results/
  split.csv           每个 GUID 的组号、外层折号和六套内折号
  oof.csv             五套 3,200 条和一套 4,000 条训练折外概率
  selection.json      分类头、文本权重、融合参数与元模型系数
  validation.csv      4,000 条外层真值、各方法预测和分支概率
  evaluation.json     逐折与整体指标、混淆矩阵、折间标准差
  analysis.json       错配、配对区间、各类别在熵分组中的正确数
  test_scores.csv     测试集最终及两路分支概率
  test_without_label.txt   511 条测试结果
  seed137/、seed2027/  新增划分的前六类文件，每次五套内折，不含全量重拟合
  stability.json      两次复核均值、差值与区间，最终采用的模型及切换条件
```

折号从 0 开始，报告折 1 对应代码的 0。`inner_i` 列中的 -1 表示该记录属于外层验证集，不能用于当前模型的内层选参。`full` 表示全量训练。未提供原始图文、模型权重、特征缓存或虚拟环境。

## 快速核验，无需重新训练

第一条命令只需 Python 3.13 标准库，不需要联网或课程数据。第二种方式把路径替换成课程原始 `project5.zip` 的实际位置，无需解压。

```powershell
python verify.py
$data = "D:\course\project5.zip"
python verify.py --archive "$data"
```

程序检查分组和折号、16 × 180 个融合候选、模型切换、元模型前向计算、33 列方法输出的逐折与整体指标，以及 511 条预测。有数据包时，还会独立重建重复组，核验数据指纹、训练标签、测试行序和字节级替换。不要使用 `python -O`。基础头和删特征对照由导出的标签重算指标，重新拟合需运行下方完整流程。

## 从原始数据重新训练

### 1. 建立环境

实测环境为 Windows 11、Python 3.13.9、PyTorch 2.7.1+cu126、RTX 4060 Laptop 8 GB。下面以 PowerShell 为例，沿用上面的 `$data`。CPU 运行时将第一条安装命令末尾的 `cu126` 换成 `cpu`。

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
& $py -m pip install -r requirements.txt
& $py checks.py
```

### 2. 一键运行

```powershell
& $py reproduce.py "$data" --out reproduced
```

运行单元测试、校验模型、提取特征、五折训练、全量选参、统计分析及独立核验。最后逐一对照 `results/` 的 21 个文件。请使用单独的输出目录。本机使用已核验的冻结特征重新拟合了三套分组五折及全量模型，再在独立目录执行固定参数复跑，21 个文件均逐字节相同。若在 CPU 运行，可加 `--device cpu`。不同设备和数值库会产生浮点差异，选参分数接近时可能影响分类结果。

### 3. 分步运行与离线复现

以下步骤与一键命令二选一。预览是可选检查。

```powershell
& $py fetch.py
& $py encode.py "$data" --preview
& $py encode.py "$data"
```

首次下载约 1.11 GB。脚本按 `models.json` 锁定两个模型的提交版本，支持断点续传。离线运行可在联网机器执行 `fetch.py`，将完整的 `weights/clip/` 与 `weights/tweet/` 复制到当前目录对应位置，再执行一次 `fetch.py` 核验。已有文件大小和摘要都正确时不会联网。

预览只计算前 12 条，不写缓存。正式提取使用 FP32、批量 48、种子 42，自动选择 CUDA 或 CPU，可在两条编码命令末尾加 `--device cpu`。特征写入 `cache/features.npz`。若改动预处理代码或更换数据导致输入摘要不匹配，请重新提取。原始短文本使用 GB18030 解码，保留否定词、标签和标点。

```powershell
& $py run.py "$data" --out reproduced
& $py verify.py --archive "$data" --out reproduced
```

`run.py` 默认重新训练所有内层与外层分类器，自动调用 `analyze.py`。如需单独重算统计分析，执行 `& $py analyze.py --out reproduced`。已有完整特征后还可选择以下命令。

```powershell
# 沿用已核验特征和发布的内层选参，重新拟合外层及全量分类头，复查所有输出
& $py reproduce.py "$data" --reuse-features --frozen --out fixed

# 只重新拟合全量分类头，生成测试预测与分数
& $py run.py "$data" --frozen --predict-only --out prediction
Get-FileHash .\results\test_without_label.txt, .\prediction\test_without_label.txt
```

`--frozen` 复用发布的选参参数、内层概率及元模型系数，适合快速复核。若只需复用上次完整训练产生的基础分类头输出，可在 `run.py` 中加 `--reuse-heads`。此选项要求本地已有与特征、分类头代码和软件版本相符的16 个缓存文件。请勿混用不同运行的输出目录。

## 模型和实验说明

1. **清洗和分组**　训练集内规范化文本相同或图像文件摘要相同的记录连边，以连通分量为组。外层种子为 42、137、2027，内层固定为 43。TF-IDF 词表、中心化均值、分类头仅用相应训练折拟合。清单外的 358 对文件不参与训练和预测。
2. **表示与融合**　冻结 Twitter-RoBERTa 和 CLIP。将推文向量、情感分数、CLIP 文本及 TF-IDF 的分类概率按内层折外 Brier 损失优化组合，图像使用中心裁切与水平翻转两个视图。用归一化熵决定图像权重，融合后除以各类频率的 β 次方并归一化。缺一路时跳过权重函数，沿用同一先验修正。
3. **选择与对照**　内层综合分为 0.6 × 准确率 + 0.4 × 宏 F1，由本实验设定。文本熵、双置信度、固定加权及独立倍率的网格和切换条件在 `protocol.md`。MLP 用 9 维输入、8 个 tanh 隐藏单元、sigmoid 输出、种子 43 和固定 β=0.45。三种逻辑回归元模型共用相同输入，均用 C=1。元模型只在外层评估性能。堆叠的缺失输入对照用该折训练端折外概率均值替代缺失分支，重算两个熵和总变差，保持标准化和元模型不变。
4. **分析**　`analysis.json` 中每个配对区间的两行依次为 2.5% 和 97.5% 分位，三列依次为准确率、宏 F1 和中性 F1 的差，单位为比例。图像仅在各自外层折内随机置换，重复 200 次。低熵到高熵的四组各 1,000 条，组内正确数按负、中、正排序。报告讨论部分的例子可在验证预测表中查找 GUID 2168 和 2747。

5. **跨种子复核**　`stability.json` 的配对区间依次对应准确率、宏 F1、中性 F1 和综合分的差。每次在两套新增划分、所有方法之间共用分组抽样次数，先按划分重算再平均。组内重复记录一并抽取。区间描述给定预测的抽样变化，不能代替独立测试。

## 参考仓库与论文

- [OpenAI CLIP](https://github.com/openai/CLIP) 和 [CLIP ViT-B/32 权重](https://huggingface.co/openai/clip-vit-base-patch32) 提供图文编码方案和模型参数。对应 Radford 等的 [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html)，ICML 2021。
- [Cardiff NLP 推文情感模型](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) 提供英文推文表示和三类情感分数。参考 Barbieri 等的 [TweetEval](https://aclanthology.org/2020.findings-emnlp.148/) 和 Camacho-Collados 等的 [TweetNLP](https://aclanthology.org/2022.emnlp-demos.5/)，用于理解任务、推文规范化与模型来源。
- [Transformers 4.57.3](https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models) 用于加载 CLIP、RoBERTa 与分词器。[scikit-learn](https://github.com/scikit-learn/scikit-learn) 用于分层分组划分、TF-IDF 与逻辑回归。分组查重、熵门控、选参流程、错配对照及提交文件核验在本目录中实现。
