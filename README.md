# Panda Individual Clustering · 无标注大熊猫个体候选聚类

一个面向相机陷阱影像的**探索性研究工程项目**：在缺少个体身份标注的条件下，用 DINOv2 全局特征、连拍弱监督对比学习和两阶段 HDBSCAN，把大熊猫脸部裁剪图整理成可供人工复核的**候选个体簇**。

> 这是从原创新训练项目（PandaPlatform）中抽离、清理的公开研究快照。**不是已发表论文，也不是已经验证的个体识别产品**；仓库只发布代码、已验证的描述性统计和文档，**不包含原始数据、特征矩阵、真实影像拼图、模型权重或个体库**。

![cse 扫描：噪声比例与最大簇规模](docs/figures/cse_tradeoff.png)

## Highlights

- **整理 450 张**脸部裁剪图的候选分群结果：一次聚类在 `cse=0.28` 时为 78 个簇、22.22% 噪声、最大簇 88 张（来自原项目存档产物）。
- **使用 84 对连拍正样本（48 组）**，在冻结的 DINOv2 ViT-B/14 特征上训练 256 维 InfoNCE 投影头，随后进行余弦距离 HDBSCAN。
- **实现两阶段聚类流程**：对一次聚类噪声二次聚类，得到 25 个噪声内子簇，另有 30 个单次样本各自成为候选标签；最终 133 个**候选标签**，原始噪声标签已归零（这是标签分配结果，**不是准确率**）。

## 研究问题

野外相机陷阱常有大量图像、缺少个体标注，长尾个体和角度/光照变化会造成聚类过度合并或过度碎片化。我们探索：

1. 预训练视觉特征能否作为无标注个体分组的起点？
2. 相机连拍产生的“同一事件正样本对”能否作为弱监督信号，训练投影头改善特征？
3. 对 HDBSCAN 噪声做二次聚类，能否在避免巨型簇的同时保留稀有个体候选？

## 方法概览

```text
授权的人脸裁剪图
  → 灰度化 + 直方图均衡（不覆盖原图）
  → 冻结 DINOv2 ViT-B/14（CLS token，768 维，L2 归一化）
  → 文件名去重后挖掘连拍正样本对
  → 仅训练 2 层 MLP 投影头（768→512→256）+ 对称 InfoNCE
  → 余弦距离矩阵（1 − cos，clip 到 [0, 2]）
  → 一次 HDBSCAN（cse=0.28，min_cluster_size=2，min_samples=1）
  → 对阶段 1 噪声再跑 HDBSCAN（cse=0.18）
  → 噪声内子簇 + 每张剩余孤立图一个候选标签
  → 导出簇质心 / manifest，供候选匹配与人工复核
```

配置见 [`configs/final_pipeline.json`](configs/final_pipeline.json)，详细说明见 [`docs/technical_report.md`](docs/technical_report.md)。

## 数据来源与保密

据项目负责人说明，原项目的面部裁剪样本来源于 **LoTE-Animal（LoTE）数据集**。LoTE-Animal 是面向濒危动物行为与视觉理解的长时程相机陷阱数据集（Liu et al., ICCV 2023），官方页面为 <https://lote-animal.github.io/>。

**本仓库不分发任何原始或派生样本数据。** 下列内容只存在原项目私有目录中，未进入公开仓库：

- 450 张真实脸部裁剪及直方图均衡图
- 原始 manifest、特征 `.npy`、连拍配对表、簇标签、拼图、t-SNE 图
- 质心个体库与逐样本文件名
- 模型权重

如果你使用 LoTE-Animal 或其衍生数据，请同时遵守原数据集许可与项目合作方要求；请勿在 Issue/PR/讨论区上传真实保护区位置、相机编号、动物个体影像或可重识别材料。数据来源说明不表示本仓库由 LoTE-Animal 作者维护或背书。

## 结果快照

下面只列**从原项目留存的结果文件中重新统计**的描述性结果；全量真实数据重跑不在本次清理快照内。

| 阶段 | 设置（如存档所示） | 簇数 | 噪声 | 最大簇 |
|---|---|---:|---:|---:|
| Raw DINOv2 + HDBSCAN | `cse=0.28`；`min_samples` 为库默认 | 9 | 95（21.11%） | 316 |
| 对比特征 + HDBSCAN | `cse=0.28, min_cluster_size=2, min_samples=1` | 78 | 100（22.22%） | 88 |
| 对比特征 + 两阶段 | 阶段 2 `cse=0.18` 只处理阶段 1 的 100 张噪声 | 78 原簇 + 25 新子簇 + 30 单次标签 = **133 个候选标签** | 0 残留 `-1` | 88 |

完整数值在 [`results/metrics.csv`](results/metrics.csv)，其中每行附有来源文件和说明。参数扫描原始数值见两个 CSV；[`docs/figures/cse_tradeoff.png`](docs/figures/cse_tradeoff.png) 由 `src/plot_sweep.py` 从扫描数据生成。

> **重要边界**：这些是聚类结构的描述性指标，不是准确率。原始 DINOv2 行和对比特征行存在 `min_samples` 等设置差异，**不能当作公平消融结论**；需要统一参数重跑后才能作比较。无个体真值标注，因此不报告“识别准确率”“真实个体数”。详见 [`docs/results_notes.md`](docs/results_notes.md)。

## 仓库结构

```text
.
├── README.md
├── requirements.txt
├── configs/final_pipeline.json
├── src/                       # 实际流程脚本（除特别标注外沿用原项目实现）
│   ├── batch_grayscale_histeq.py
│   ├── extract_features_dinov2.py
│   ├── mine_burst_pairs.py
│   ├── train_infonce_projector.py
│   ├── cluster_dbscan_from_features.py   # 早期基线
│   ├── cluster_hdbscan_from_features.py
│   ├── refine_noise_hdbscan.py
│   ├── export_individual_library.py
│   ├── match_library.py                  # 新增：质心库近邻匹配
│   ├── plot_sweep.py                     # 新增：扫描曲线图
│   ├── visualize_embedding_2d.py
│   ├── montage_clusters.py
│   └── combine_montage_pages.py
├── results/
│   ├── metrics.csv
│   ├── cse_sweep_raw_dinov2.csv
│   └── cse_sweep_contrastive.csv
├── docs/
│   ├── technical_report.md
│   ├── results_notes.md
│   ├── experiment_log.md
│   └── figures/cse_tradeoff.png
└── tests/test_synthetic_pipeline.py       # 纯合成数据端到端 smoke test
```

## Quick Start（合成数据）

推荐 Python 3.10；依赖见 [`requirements.txt`](requirements.txt)。

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m unittest tests.test_synthetic_pipeline -v
```

该测试不需要任何真实图像：它生成 4 组可分的人工特征，依次调用 HDBSCAN → 噪声二次聚类 → 个体库导出 → 质心匹配，验证接口和核心流程。测试环境需能加载 `hdbscan` 的原生依赖；使用 conda 时请先激活对应环境（本项目曾在 `panda_id` 环境验证，Python 3.10.20，torch 2.10.0，hdbscan 0.8.42，scikit-learn 1.7.2，numpy 2.2.6）。

## 真实数据流程（需要获授权的数据和本地执行）

以下命令是流程示意；路径与参数请以各脚本 `--help` 为准。真实的原始数据、特征与输出目录必须放在受控位置，不要提交到 Git。

```bash
# 0) 预处理：输入目录必须显式指定，输出默认为 ../<目录名>_histeq
python src/batch_grayscale_histeq.py --image-root /path/to/authorized/faces --out-dir work/faces_histeq

# 1) DINOv2 特征
python src/extract_features_dinov2.py --image-root work/faces_histeq --out-dir work/dinov2_cluster --model vitb14

# 2) 连拍正样本对 + 投影头
python src/mine_burst_pairs.py --manifest work/dinov2_cluster/manifest.json --out-json work/dinov2_cluster/positive_pairs.json
python src/train_infonce_projector.py --work-dir work/dinov2_cluster --pairs-json work/dinov2_cluster/positive_pairs.json --out-dir work/dinov2_contrastive --epochs 300 --seed 42

# 3) 两阶段聚类
python src/cluster_hdbscan_from_features.py --work-dir work/dinov2_contrastive --cluster-selection-epsilon 0.28 --min-cluster-size 2 --min-samples 1 --out-prefix contrastive_
python src/refine_noise_hdbscan.py --cluster-labels work/dinov2_contrastive/contrastive_cluster_labels.json --features-npy work/dinov2_contrastive/features.npy --out-dir work/refined --stage2-cse 0.18

# 4) 导出质心库并匹配查询
python src/export_individual_library.py --cluster-labels work/refined/refined_cluster_labels.json --features-npy work/dinov2_contrastive/features.npy --out-dir work/individual_library
python src/match_library.py --queries work/query_features.npy --centroids work/individual_library/centroids.npy --label-order work/individual_library/individual_label_order.json --threshold 0.28
```

`train_infonce_projector.py` 的 `torch.hub` 首次运行需要从网络加载 DINOv2 权重；聚类与库导出在 CPU 上即可完成。

## 可复现性与验证状态

- **本次实际验证**：`tests/test_synthetic_pipeline.py` 通过（HDBSCAN → 二次聚类 → 导出 → 匹配）。
- **从原项目存档重新统计**：`results/metrics.csv` 中的 `n_clusters`、`n_noise`、`max_cluster_size`、两阶段标签数等；均未在本次打包中重跑全量 450 张数据。
- **未验证 / 不纳入结果**：受监督的物种/行为/个体分类精度、人工抽查准确率、效率提升、人工替代率、推理时延等原报告叙述中的指标，未找到与之一致的公开评估记录，因此本仓库**不主张**这些数字。

完整边界见 [`docs/results_notes.md`](docs/results_notes.md) 与 [`docs/experiment_log.md`](docs/experiment_log.md)。

## 已知限制

- **候选标签不等于真实个体**：133 个标签包含单次样本；不能当作保护区个体数量。
- “无 `-1` 残留”由规则保证（每张剩余噪声单独成标签），不表示零错误。
- 聚类参数是在同一批无标注数据上通过扫描权衡选择的，没有独立验证集；存在调参偏差。
- 单次运行结果，尚无多种子稳定性分析；原始 DINOv2 与对比特征的存档设置不完全一致，消融需要统一重跑。
- 该流程面向人工复核和候选档案构建，不能替代正式个体识别、保护管理决策或生态学结论。

## 许可与引用

本仓库暂未附开放源代码许可证；代码公开可见仅供查看与评估，复用/再分发请先联系维护者。原始数据与第三方权重受各自许可与合作协议约束。

方法参考：DINOv2（Oquab et al., 2023）、InfoNCE / CPC（van den Oord et al., 2018）、HDBSCAN（Campello et al., 2013）。数据来源致谢：**LoTE-Animal: A Long Time-span Dataset for Endangered Animal Behavior Understanding**（Liu et al., ICCV 2023）。

相关工程仓库：[PandaPlatform](https://github.com/che-melsm/PandaPlantform) — Django + Vue 的监测数据管理与分析平台。
