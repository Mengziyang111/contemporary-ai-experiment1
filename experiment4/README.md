# 作业四：Multi30k 德英翻译

孟子阳，10245501476

课程仓库：https://github.com/Mengziyang111/contemporary-ai-experiment1

实现参数接近的双层GRU和Transformer序列到序列模型，并加入GRU注意力对照。保持Multi30k原始29000/1014/1000划分，分词器仅拟合训练集，每模型两档学习率，以完整验证集BLEU-4选型后统一测试。

## 实测结果

| 模型 | 参数量 | 测试BLEU-4 | ROUGE-L | BERTScore F1 |
|---|---:|---:|---:|---:|
| GRU | 3,074,048 | 19.28 | 0.4916 | 0.7538 |
| GRU+Attention | 3,123,200 | 34.70 | 0.6341 | 0.8227 |
| Transformer | 3,227,200 | 38.42 | 0.6738 | 0.8507 |

全部六组真实训练各20轮，三模型均选中初始学习率0.001。报告沿用教师模板，共5页。

## 安装与运行

在本目录运行，建议Python 3.13、NVIDIA CUDA 12.6兼容环境。CPU可运行但较慢。

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python prepare_data.py
.venv/Scripts/python check_models.py
.venv/Scripts/python -u train.py --epochs 20 --patience 5
.venv/Scripts/python download_eval_model.py
.venv/Scripts/python evaluate.py
.venv/Scripts/python verify_results.py
.venv/Scripts/python build_report.py
tectonic ../output/experiment4/report.tex
```

报告沿用提供的LaTeX模板，构建需要Tectonic及其可联网下载的TeX包。`report_template.tex`保留原始模板；输出在上一级`output/experiment4/`。提交包中的`report.pdf`可直接查看。

每组训练最多20轮，batch128，seed42，dropout0.2，label smoothing0.1，AdamW、余弦学习率和梯度裁剪1；连续5轮验证BLEU-4不改善则停止。完整配置、耗时、环境版本及数据哈希见`results/`。更改配置后应指定新的`--results-dir`；同配置中断可从本地last.pt恢复。

## 结果文件与指标

- `results/runs/*/history.csv`：每轮NLL、验证BLEU-4、裁剪前梯度范数、学习率和训练/验证耗时。
- `results/selection.json`：测试前冻结的每类模型及候选配置。
- `results/summary.json`：测试BLEU-1/2/4、ROUGE-L、BERTScore及协议。
- `results/*_test_predictions.json`：按原始测试顺序的预测与逐句指标。
- `results/environment.json`：真实训练环境、数据revision和SHA-256、仅训练集分词证据。

BLEU是大小写敏感、13a分词的语料级累计指标，最高阶分别1、2、4，尺度0--100。ROUGE-L使用默认不词干化的句级F1平均，尺度0--1。BERTScore使用作业指定的microsoft/deberta-large-mnli（默认18层、无IDF、无baseline rescaling、默认慢分词器），返回平均F1。只将模型路径改为同一官方revision的本地缓存，其他指标默认配置保持一致。

所有模型均以FP32贪心生成，EOS结束、最多80词元。训练NLL是在线批次记录，启用dropout；验证NLL在每轮结束固定参数计算。训练时间与完整验证时间分别记录，均GPU同步，不包含检查点写盘。结果为单种子实验，跨硬件或库版本不保证逐位一致。

提交包排除数据集、分词缓存、虚拟环境和所有模型权重；复现时需重新下载数据与评估模型、重新训练。
