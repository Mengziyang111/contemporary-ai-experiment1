# 当代人工智能作业三 CIFAR-10图像分类

姓名：孟子阳　学号：10245501476

代码仓库：[当代人工智能课程实验](https://github.com/Mengziyang111/contemporary-ai-experiment1)　|　[作业三代码](https://github.com/Mengziyang111/contemporary-ai-experiment1/tree/main/experiment3)

本项目实现自建CNN的训练、验证选型、独立测试和误分类分析。四组实验依次检验数据增强、余弦学习率调度、SE通道注意力。最终模型在官方10,000张测试图像上正确分类8,801张，准确率为 **88.01%**。

[查看5页实验报告](../output/experiment3/CIFAR10_实验报告_孟子阳_10245501476.pdf)。完整曲线、预测记录和最佳检查点保存在 `results/`。

## 实测结果

| 运行 | 最佳验证准确率 | 最佳轮次 |
|---|---:|---:|
| A：基础CNN | 81.34% | 73 |
| B：加入数据增强 | 88.16% | 67 |
| C：增强与余弦学习率 | **88.62%** | **58** |
| D：增强、余弦学习率与SE | 88.36% | 73 |

按验证集选择C组第58轮检查点，再进行一次独立测试；测试Macro-F1为0.87995。SE在本次单种子对照中没有提升最佳验证准确率。

## 数据与评估协议

- 使用官方下载的CIFAR-10 Python归档，下载地址及MD5/SHA-256记录在 `data/provenance.json`。官方MD5为 `c58f30108f718f92721af3b95e74349a`。
- 官方训练集50,000张，按类别分层划为训练45,000张、验证5,000张；每类分别4,500/500张，随机种子42。官方测试集10,000张，每类1,000张。
- RGB均值、标准差只从45,000张训练子集计算。验证和测试没有随机增强。
- 每组内按最高验证准确率选择检查点，准确率相同则选择较低验证损失；各组之间采用相同规则，最后以run_id作为完全平手的确定性规则。
- 四组训练完成并生成 `selection.json` 后，才评估选中模型的官方测试集。测试结果不用于选型或进一步调参，也不将训练和验证合并重训。

## 环境安装

实测使用Windows与NVIDIA GPU。实际版本及硬件以 `results/metadata.json` 为准。推荐独立虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements-common.txt
```

CUDA 12.6版需要兼容的NVIDIA驱动。只使用CPU时，将PyTorch安装命令改为CPU索引 `https://download.pytorch.org/whl/cpu`，训练会更慢。核心训练、评估和Grad-CAM不依赖torchvision。

中文PDF报告生成需要可嵌入的中文TrueType字体。Windows上自动查找微软雅黑、黑体或宋体；其他系统可通过 `build_report.py --font 字体路径` 指定。报告生成不依赖Microsoft Word。

## 完整运行

在本目录下执行：

```powershell
.\.venv\Scripts\python.exe -u train.py --phase all --epochs 80 --batch-size 256 --seed 42
.\.venv\Scripts\python.exe analyze.py
.\.venv\Scripts\python.exe gradcam.py
.\.venv\Scripts\python.exe report_plots.py
.\.venv\Scripts\python.exe verify_results.py
.\.venv\Scripts\python.exe build_report.py --results-dir results --output-dir ../output/experiment3
```

默认会从官方站点下载数据并核验。网络较慢时，可以使用 `download_parallel.py` 分段下载同一官方归档，MD5通过后再运行训练；该工具不是模型或数据来源的替代品。

训练每轮保存 `last.pt`（恢复检查点）和 `history.csv`，验证指标改善时保存 `best.pt`。若同一配置中断，重新执行同一命令即可继续。若改变种子、轮数或批大小，请用新的 `--results-dir`，防止旧记录被覆盖。

只复查已冻结方案的测试预测时可运行 `train.py --phase test`；已有完整测试记录会保持不变。要独立重新训练整个实验，请另用结果目录。

## 模型与四组对照

网络为三个双卷积块，通道数32/64/128。每块为两次 `3x3 Conv -> BatchNorm -> ReLU`，再接2x2最大池化；末端为全局平均池化、Dropout(0.2)、128到10的线性分类层，输出原始logits。

| 运行 | 增强 | 学习率 | SE注意力 |
|---|---|---|---|
| A_baseline | 无 | 固定0.001 | 无 |
| B_augmentation | 随机裁剪与水平翻转 | 固定0.001 | 无 |
| C_cosine | 同B | 余弦下降到0.00001 | 无 |
| D_se_attention | 同B | 同C | 每块一个，压缩率8 |

全部使用交叉熵、AdamW、weight decay=0.0005、batch size=256、80轮、seed=42。卷积Kaiming初始化；CUDA上使用AMP。增强为reflect padding=4、独立32x32随机裁剪、水平翻转概率0.5；使用原生PyTorch按批操作，输入缓存以uint8存放显存，减少CPU加载开销。

基础模型288,746个参数，SE版294,374个参数。SE模块按全局池化、两层通道变换和Sigmoid生成权重，再对原特征逐通道相乘。

## 结果文件

- `results/runs/*/history.csv`：逐轮训练/验证损失、准确率、学习率及耗时。
- `results/runs/*/metrics.json`：最优轮、验证指标、配置、参数量与训练耗时。
- `results/runs/*/best.pt`：选定检查点；`last.pt`仅用于恢复训练。
- `results/selection.json`：在测试前冻结的最终模型及选型依据。
- `results/test_predictions.csv`：按官方测试顺序的10,000条真实标签、预测、置信度及10类概率。
- `results/analysis.json`、`per_class_metrics.csv`：总体和每类指标、混淆矩阵及误例索引。
- `results/figures/`：学习曲线、验证对照、计数/归一化混淆矩阵、每类指标、错误样例及Grad-CAM。
- `results/gradcam.json`：真实可视化样本、目标类别、层与热图大小。
- `results/verification.json`：独立一致性检查结果。
- `results/metadata.json`、`split_indices.*`：环境、数据摘要、标准化与固定划分。

训练曲线是在增强、Dropout和不断更新参数的过程中累计的小批量指标；验证曲线在每轮结束后以确定性输入和eval模式计算。两者差距不能直接等同纯粹的泛化误差。

每类“准确率”定义为该真实类别中预测正确的比例，与该类Recall相同；混淆矩阵行是真实类别，列是预测类别。Softmax置信度不是经校准的正确概率。

Grad-CAM针对预测类别，从最后卷积块ReLU后的8x8特征生成梯度加权热图，再双线性放大。它用于事后分析，分辨率有限，不能证明因果关系。

## 复现边界

本次每组一个种子，不能用单次微小差异证明统计显著性。固定随机种子和cuDNN确定性设置有助于复现，但跨硬件、PyTorch版本与混合精度实现仍可能有数值差异。训练耗时包含每轮验证、日志和检查点操作，也受GPU占用及电源状态影响。

数据集、虚拟环境和下载缓存不需要放入提交包。保留代码、依赖、报告、完整结果和best检查点即可复查。

GitHub仓库的报告位于 `output/experiment3/`。提交ZIP中报告位于顶层 `report/`，可直接打开其中的PDF。

## 参考

1. Krizhevsky, Learning Multiple Layers of Features from Tiny Images, 2009；CIFAR-10：https://www.cs.toronto.edu/~kriz/cifar.html
2. 课程课件 `nn basics.pptx`、`vision_07_cnns.pptx`。
3. Hu et al., Squeeze-and-Excitation Networks, CVPR 2018。
4. Loshchilov and Hutter, Decoupled Weight Decay Regularization, ICLR 2019。
5. Selvaraju et al., Grad-CAM, ICCV 2017。
