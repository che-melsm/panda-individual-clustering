# 基于连拍弱监督与两阶段密度聚类的无标注大熊猫个体候选分组

**Technical Report（draft）** · 2026-12-22 · Author: che-melsm

> 这不是同行评审论文，也不是已验证的个体识别系统。本报告只使用能从原项目留存产物复核的描述性结果；数据、特征权重、真实影像与个体库不随仓库公开。

## Abstract

相机陷阱图像数量大、个体身份标注稀缺，使野生动物个体监测难以直接使用受监督识别。本文整理一个无标注个体候选分组流程：以 DINOv2 ViT-B/14 的全局特征为起点，利用相机连拍构造正样本对，在冻结骨干上训练一个 256 维 InfoNCE 投影头，再以余弦距离的两阶段 HDBSCAN 形成候选簇并导出质心库。原项目存档的 450 张脸部裁剪特征在一次聚类（`cse=0.28`）得到 78 个簇、22.22% 噪声与最大簇 88 张；对噪声二次聚类（`cse=0.18`）后新增 25 个子簇，30 张孤立图各自成为单次标签，最终得到 133 个候选标签。我们明确这些数字是聚类结构的描述，而非身份识别准确率或真实个体数；同时指出现有证据的局限与后续评估方案。

## 1 Introduction

红外相机陷阱能在不干扰野生动物的情况下产生长期、多样的影像，但个体级监测通常需要专家对每一只动物建档。野外个体没有身份标签，且存在跨时间、角度、遮挡和光照变化；少数个体出现频繁而长尾个体只出现一两次。本文探索一个更弱的目标：在没有人工 ID 标注时，将可能属于同一个体的脸部裁剪图分组，供后续人工复核与半监督流程使用。

项目本身是一个工程—研究混合原型：原系统 PandaPlatform 负责上传、管理、分析与地图展示；本仓库抽取其中较有研究形态的个体候选聚类环节独立呈现。贡献应被理解为**问题设定、弱监督信号利用、现有组件的组合与实证记录**，而不是提出全新的聚类算法。

## 2 Data and task

据项目说明，原项目使用的面部裁剪样本来源于 LoTE-Animal 数据集（Liu et al., ICCV 2023）；原始数据受其官方许可与项目合作约定约束。打包时可复核的样本规模为 450 张脸部裁剪图，无个体身份真值标签。因此任务是**无监督候选分组**而非闭集分类：输入为 L2 归一化图像特征，输出为每个样本的候选簇标签（含单次标签）。

预处理为灰度化与直方图均衡（`cv2.equalizeHist`），不修改原图。它用于减少光照与颜色差异，但其独立贡献尚未在统一、可复现的消融中验证。

## 3 Method

### 3.1 Global features

固定 DINOv2 `dinov2_vitb14`（`torch.hub`）：短边缩放到 256、中心裁剪 224×224、ImageNet 标准化；取 CLS token 得 768 维特征并逐行 L2 归一化。

### 3.2 Burst weak supervision and projection head

对文件名去掉括号序号后同组的连拍图像组内两两配对，存档得到 84 对、48 组。冻结骨干，仅训练 `Linear(768→512) → ReLU → Linear(512→256)`。损失为对称 InfoNCE（温度 0.07），AdamW，学习率 1e-3、权重衰减 1e-4、300 epochs、batch size 128、seed 42；输出向量 L2 归一化。动机是连拍中的同一只动物在很短间隔内姿态略有变化，可作为正样本对；但这一正样本假设本身是弱标注，仍需人工与数据许可约束。

### 3.3 Two-stage HDBSCAN

距离为余弦距离 `d = 1 − cos`，裁剪到 [0, 2]，对角置 0。阶段 1 用 HDBSCAN（`cluster_selection_epsilon=0.28`、`min_cluster_size=2`、`min_samples=1`）。`cse` 越大越容易合并、噪声越少，但可能产生巨型簇；参数扫描保存于 `results/cse_sweep_contrastive.csv`。

阶段 2 仅对阶段 1 的噪声子集再用同距离 HDBSCAN（`cse=0.18`、`min_cluster_size=2`、`min_samples=1`）。新簇获得新整数 id；仍为噪声的单张图各自获得独立候选标签（“单次标签”）。随后对每个候选簇求成员特征均值并 L2 归一化为质心，导出 `manifest.json`、`centroids.npy` 与标签顺序，供 `src/match_library.py` 做最近质心匹配。

## 4 Results and analysis

下表只列从原项目留存产物复核的**描述性统计**（见 `results/metrics.csv`）。

| 阶段 | 关键设置 | 簇数 | 噪声 | 最大簇 |
|---|---|---:|---:|---:|
| Raw DINOv2 + HDBSCAN（探索基线） | cse=.28；min_samples 为库默认 | 9 | 95（21.11%） | 316 |
| 对比特征 + HDBSCAN（阶段 1） | cse=.28；mcs=2；min_samples=1 | 78 | 100（22.22%） | 88 |
| 阶段 2（噪声内二次聚类） | cse=.18；只处理 100 张噪声 | +25 子簇 +30 单次标签 → 133 候选标签 | 残留 −1 为 0 | 88 |

**观察。** 参数扫描显示噪声比例随 `cse` 增大而下降，同时最大簇迅速增大；在对比特征上 `cse=0.28` 是原项目在避免明显巨型簇与保留噪声之间的取舍。二次聚类把原本被丢弃的 100 张噪声拆成 25 个新子簇与 30 个单次标签，使所有样本都有可复核的候选标签。它展示的是聚类工作流与参数敏感性，而不是对个体身份准确性的证明。

**不能据此声称。** 133 不是实际个体数；0 残留噪声是规则后果；“原始 DINOv2 的 max cluster 316 →对比特征 88”的对比受 `min_samples` 等配置不一致影响，不是公平消融。原项目结题材料中的分类精度、人工抽查准确率与部署效率数字缺少一致可追溯的评估记录，本报告不引用。

## 5 Limitations and next steps

1. **没有真值标签**：需要受控的身份标注或盲法人工复核协议与置信区间；当前不报告识别准确率。
2. **参数调优偏差**：阈值在同一批无标注数据上选定，没有独立验证集。
3. **公平基线与重复性**：需统一预处理、`min_samples` 与种子，重复运行并报告稳定性。
4. **数据与伦理**：真实影像、位置、个体库不公开；任何二次使用需遵从 LoTE-Animal 与项目合作方许可。
5. **工程边界**：当前公开的是研究代码与配置；不包含训练权重、完整 API 部署或生产级服务。

## 6 Conclusion

该原型把“连拍弱监督 → 投影头 → 两阶段 HDBSCAN → 候选质心库”串成可运行流程，并在无监督条件下给出可供人工复核的候选分组结构。下一步的价值不在增加更多醒目数字，而在建立可核验的评估、公平消融与稳定性证据。

## References

- Liu, D., Hou, J., Huang, S., Liu, J., He, Y., Zheng, B., Ning, J., Zhang, J. *LoTE-Animal: A Long Time-span Dataset for Endangered Animal Behavior Understanding.* ICCV 2023.
- Oquab, M., et al. *DINOv2: Learning Robust Visual Features without Supervision.* arXiv:2304.07193, 2023.
- van den Oord, A., Li, Y., Vinyals, O. *Representation Learning with Contrastive Predictive Coding.* arXiv:1807.03748, 2018.
- Campello, R. J. G. B., Moulavi, D., Sander, J. *Density-Based Clustering Based on Hierarchical Density Estimates.* PAKDD 2013.
