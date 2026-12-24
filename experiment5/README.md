# 实验五 · 多模态情感分析

孟子阳　10245501476　|　[实验报告（8 页）](report.pdf)　|　[测试集预测](results/test_without_label.txt)　|　[GitHub 项目目录](https://github.com/Mengziyang111/contemporary-ai-experiment1/tree/main/experiment5)

给定一条短文本和一张配图，预测 `negative`、`neutral` 或 `positive`。我想知道哪些文本最需要配图来判断情感，因此保留了两条可以独立预测的分支，并记录加入图像前后每条样本的判断。

## 主要结果

同一批 800 条外层验证样本，固定分类器和类别先验修正参数。单模态消融关闭一路输入，保留另一路的概率，沿用相同的先验修正。

| 输入或方法 | 正确数 | 准确率 | 宏平均 F1 | 中性 F1 |
| --- | ---: | ---: | ---: | ---: |
| 仅文本 | 574 | 71.75% | 61.20% | 38.36% |
| 仅图像 | 579 | 72.38% | 62.75% | 42.11% |
| 图文固定加权 | 618 | 77.25% | 67.19% | 45.39% |
| **图文熵门控** | **619** | **77.38%** | **67.47%** | **46.04%** |

- 相对仅文本，图像纠正了 73 条错误，也引入 28 条新错误。按文本预测熵分成四组，每组 200 条，从低到高依次净增 0、0、18、27 条正确判断。
- 打乱图文配对 200 次，平均准确率降至 69.19%。门控与固定加权只差 1 条，单次外层划分不足以说明门控稳定占优。
- 测试集没有公开真值。511 条输出中有 152 条负面、29 条中性、330 条正面，这些是预测分布。提交文件保持原表头、GUID 顺序和换行，只替换 `null`。

## 目录

以下命令均在仓库的 `experiment5/` 或提交包解压后的同名实验根目录执行，当前目录中应能看到 `run.py`。压缩包根目录另放了一份便于直接取用的 `test_without_label.txt`，与 `results/` 内文件逐字节一致。

```text
README.md                操作说明与参考来源
report.pdf               模型、排错、验证、消融和案例分析
requirements.txt         实验依赖及版本
protocol.md              验证方案和补充实验的采用条件
models.json              模型仓库、固定版本、文件大小及摘要
dataset.py               读取原始 ZIP、文本清洗、图文查重分组、写回模板
fetch.py                 下载并校验模型文件
encode.py                冻结编码器，提取原文、清洗文本和两个图像视图的特征
fusion.py                折内拟合、超参数选择、融合和缺失输入处理
run.py                   外层评估、配对重采样、错配对照、全量重拟合及预测
analyze.py               重复组重叠、熵分组、模型分歧和输出顺序分析
checks.py                数据与模型行为的六项单元测试
verify.py                仅用标准库重算选参、验证指标及最终标签
results/
  split.csv              4,000 条数据的分组和折号，-1 表示外层验证
  oof.csv                3,200 条训练样本的折外概率
  selection.json         分类头参数、组合权重、搜索分数和最终配置
  validation.csv         800 条验证预测、真值和各分支概率
  evaluation.json        指标、混淆矩阵、重采样区间与错配实验
  analysis.json          分组与错例分析的汇总
  test_scores.csv        测试集各分支概率和最终概率
  test_without_label.txt 511 条提交结果
```

原始数据、预训练权重、特征缓存及虚拟环境均未随附。GitHub 中的 `submission/` 提供整包下载。

## 先检查随附结果

使用 Python 3.13 在上述目录执行以下命令。第一条不需要数据、联网或第三方库。后两行请把路径换成课程下发的原始 `project5.zip`，无需解压或改名。

```powershell
python verify.py
$data = "D:\course\project5.zip"
python verify.py --archive "$data"
```

出现两行 `PASS` 表示第二次核验通过。程序会检查分组无交叉、90 组融合参数、4 种拼接比例、验证集所有方法的指标、缺失输入预测和 511 条标签。提供原始包后还会核对训练真值，并按字节检查输出是否只替换了模板中的空标签。请保留 Python 默认的断言检查。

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

### 2. 下载并核验权重，提取特征

```powershell
& $py fetch.py
& $py encode.py "$data" --preview
& $py encode.py "$data"
```

首次下载约 1.11 GB。脚本按 `models.json` 锁定两个模型的提交版本，支持断点续传。离线运行可在联网机器执行 `fetch.py`，将完整的 `weights/clip/` 与 `weights/tweet/` 复制到当前目录对应位置，再执行一次 `fetch.py` 核验。已有文件大小和摘要都正确时不会联网。

预览只计算前 12 条，不写缓存。正式提取使用 FP32、批量 48、种子 42，自动选择 CUDA 或 CPU，可在两条编码命令末尾加 `--device cpu`。特征写入 `cache/features.npz`。若改动预处理代码或更换数据导致输入摘要不匹配，请重新提取。原始短文本使用 GB18030 解码，保留否定词、标签和标点。

### 3. 完整选参、评估与预测

```powershell
& $py run.py "$data" --out reproduced
& $py analyze.py --out reproduced
& $py verify.py --archive "$data" --out reproduced
Get-FileHash .\results\test_without_label.txt, .\reproduced\test_without_label.txt
```

输出单独写入 `reproduced/`，可对照 `results/`。希望只看训练折选参时运行 `& $py run.py "$data" --tune-only --out pilot`。如需跳过选参，在完成特征提取后运行以下两行，程序读取发布的参数并核对划分，重新拟合分类器并预测。

```powershell
& $py run.py "$data" --frozen --out fixed
& $py verify.py --archive "$data" --out fixed
```

本机在独立目录从原 ZIP 和已核验权重重新提取特征，完整选参与固定参数两条流程的 `selection.json`、`validation.csv`、`test_scores.csv` 和 `test_without_label.txt` 都与发布结果一致。不同 GPU、CPU 或数值库可能产生浮点差异，尤其是得分接近的候选项。可用固定参数流程区分编码差异和选参差异。

## 实验设计

1. **划分**　用规范化文本相同或 JPEG 字节相同的关系得到 3,810 个连通分量。分层分组五折取第一折作外层验证，种子 42。其余 3,200 条按种子 43 做四折交叉验证。只在各训练折拟合中心化参数、词表和分类头。GUID 仅用于配对和恢复顺序。
2. **表征**　文本分支包括 Twitter-RoBERTa 首词元向量与情感分数、CLIP 文本向量、词与字符 TF-IDF。图像分支用 CLIP 编码中心裁切和水平翻转视图。编码器冻结，带 L2 正则的逻辑回归分类头在训练折拟合。分类头正则参数与文本组合权重由折外 Brier 损失选择。
3. **融合**　按文本三类概率的归一化熵给图像分配权重，上限为 0.60。融合概率除以训练类别占比的 0.45 次方后归一化。选择依据为训练折外的 0.6 × 准确率 + 0.4 × 宏平均 F1，权重由本实验设定。额外混入拼接头未满足[预先约定的提升条件](protocol.md)，最终该权重为 0。
4. **评估**　比较文本清洗、翻转、CLIP 特征拼接和概率平均。固定最终分类器做单模态消融，并以连通分量为单位进行 2,000 次配对自助抽样。报告第 7 页的两个案例可通过 GUID 2168、2747 在 `validation.csv` 和课程原始数据中对应查找。
5. **预测**　确定超参数后，在完整 4,000 条有标签样本上更新词表、中心化均值、分类头和类别先验，按原模板顺序预测 511 条测试样本。清单之外的 358 对文件未参与训练或预测。

## 参考仓库与论文

- [OpenAI CLIP](https://github.com/openai/CLIP) 和 [CLIP ViT-B/32 权重](https://huggingface.co/openai/clip-vit-base-patch32) 提供图文编码方案和模型参数。对应 Radford 等的 [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html)，ICML 2021。
- [Cardiff NLP 推文情感模型](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) 提供英文推文表示和三类情感分数。参考 Barbieri 等的 [TweetEval](https://aclanthology.org/2020.findings-emnlp.148/) 和 Camacho-Collados 等的 [TweetNLP](https://aclanthology.org/2022.emnlp-demos.5/)，用于理解任务、推文规范化与模型来源。
- [Transformers 4.57.3](https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models) 用于加载 CLIP、RoBERTa 与分词器。[scikit-learn](https://github.com/scikit-learn/scikit-learn) 用于分层分组划分、TF-IDF 与逻辑回归。分组查重、熵门控、选参流程、错配对照及提交文件核验在本目录中实现。
