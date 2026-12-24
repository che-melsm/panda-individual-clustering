# Panda Individual Clustering

[![CI](https://github.com/che-melsm/panda-individual-clustering/actions/workflows/ci.yml/badge.svg)](https://github.com/che-melsm/panda-individual-clustering/actions/workflows/ci.yml)

基于图像特征与密度聚类的无标注大熊猫个体候选分组流程。输入为授权使用的人脸裁剪图，输出为候选簇标签、簇质心库及匹配结果。

## 方法

```text
人脸裁剪图
  → 灰度化 + 直方图均衡
  → DINOv2 ViT-B/14，CLS token，768 维，行 L2 归一化
  → 按文件名中的连拍序号挖掘正样本对
  → 冻结骨干，训练 2 层 MLP 投影头（768 → 512 → 256）+ 对称 InfoNCE
  → 余弦距离矩阵（1 − cos，clip 至 [0, 2]）
  → 阶段 1：HDBSCAN（cse=0.28，min_cluster_size=2，min_samples=1）
  → 阶段 2：仅对阶段 1 噪声再跑 HDBSCAN（cse=0.18）
  → 输出候选簇、单次标签与个体质心库
```

流程配置见 [`configs/final_pipeline.json`](configs/final_pipeline.json)。参数、方法细节与实验记录见 [`docs/technical_report.md`](docs/technical_report.md)、[`docs/experiment_log.md`](docs/experiment_log.md)。CV／面试用的一页研究小结见 [`docs/one_page_summary.md`](docs/one_page_summary.md)。

## 数据来源

原项目的人脸裁剪图来自 **LoTE-Animal（LoTE）数据集**。LoTE-Animal 是用于濒危动物行为与视觉理解的长时程相机陷阱数据集（Liu et al., ICCV 2023，<https://lote-animal.github.io/>）。

仓库不分发原始图像，也不分发全量 450 张样本的特征文件、簇标签 JSON、簇拼图、个体库或模型权重。LoTE-Animal 数据的使用需遵循原数据集许可与项目合作约定。

## 实现要点

- 预处理：`cv2.equalizeHist` 灰度均衡，不覆盖原图。
- 特征：`torch.hub` 加载 `dinov2_vitb14`，短边 256 → CenterCrop 224×224 → ImageNet 标准化，取 CLS token。
- 弱监督：同一相机连拍文件名去掉括号序号后同组配对；正常训练配置为对称 InfoNCE，温度 0.07，300 epochs，batch size 128，AdamW，lr 1e-3，weight decay 1e-4，seed 42。
- 聚类：预计算余弦距离，HDBSCAN；扫参脚本支持 `cluster_selection_epsilon` 网格搜索。
- 候选库：簇内特征均值 → L2 归一化 → `centroids.npy` + `manifest.json` + `individual_label_order.json`。
- 查询：`match_library.py` 对查询特征取最近质心；相似度 ≥ 阈值（默认 0.28）时归入对应候选，否则记为 `candidate_new`。

## 结果快照

以下数值由原项目留存输出重新统计；输入为 450 张无身份标注的人脸裁剪特征。

| 阶段 | 配置 | 簇数 | 噪声 | 最大簇 |
|---|---|---:|---:|---:|
| Raw DINOv2 + HDBSCAN | cse=0.28，min_samples 为库默认 | 9 | 95（21.11%） | 316 |
| 对比特征 + HDBSCAN | cse=0.28，min_cluster_size=2，min_samples=1 | 78 | 100（22.22%） | 88 |
| 对比特征 + 两阶段 | 阶段 2 仅处理 100 张噪声，cse=0.18 | 78 个原簇 + 25 个新子簇 + 30 个单次标签 = 133 个候选标签 | 0 | 88 |

其中，原始特征与对比特征的存档运行使用了不同的 `min_samples` 默认值，前者仅作历史基线记录。数据没有个体身份真值，因此结果是聚类结构统计，不是识别准确率；133 个候选标签包含 30 个单次标签。

完整统计见 [`results/metrics.csv`](results/metrics.csv)；计算口径和未纳入的早期指标见 [`docs/results_notes.md`](docs/results_notes.md)。

## 目录结构

```text
.
├── README.md
├── requirements.txt
├── configs/final_pipeline.json
├── src/
│   ├── batch_grayscale_histeq.py
│   ├── extract_features_dinov2.py
│   ├── mine_burst_pairs.py
│   ├── train_infonce_projector.py
│   ├── cluster_dbscan_from_features.py
│   ├── cluster_hdbscan_from_features.py
│   ├── refine_noise_hdbscan.py
│   ├── export_individual_library.py
│   ├── match_library.py
│   ├── plot_sweep.py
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
│   ├── one_page_summary.md
│   └── figures/cse_tradeoff.png
└── tests/test_synthetic_pipeline.py
```

## 快速验证

Python 3.10/3.11 环境，依赖见 [`requirements.txt`](requirements.txt)。

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m unittest tests.test_synthetic_pipeline -v
```

合成测试生成 4 组可分的人工特征，依次运行 HDBSCAN → 噪声二次聚类 → 质心库导出 → 匹配；不运行 DINOv2 特征提取、投影头训练或 OpenCV 预处理。

- 原打包记录（`panda_id` 环境）：Python 3.10.20、torch 2.10.0、hdbscan 0.8.42、scikit-learn 1.7.2、numpy 2.2.6。
- 维护复测（Python 3.11.7、hdbscan 0.8.42、scikit-learn 1.8.0、numpy 1.26.4，2026-12-22）：`python -m unittest discover -s tests -p 'test_*.py' -v`，1 个测试通过。
- GitHub Actions 在每次 push / pull request 上用 Python 3.11 运行同一个合成测试（[`.github/workflows/ci.yml`](.github/workflows/ci.yml)）。CI 只安装该测试需要的 `numpy`、`scikit-learn`、`hdbscan`，版本与上方维护复测一致；不运行 DINOv2 特征提取、OpenCV 预处理、投影头训练或真实数据流程。

重新生成扫描图：

```bash
python src/plot_sweep.py --csv results/cse_sweep_contrastive.csv --out docs/figures/cse_tradeoff.png
```

## 完整数据流程

以下为在获授权数据上的运行顺序，参数以各脚本 `--help` 为准。输入、特征与输出目录应放在本地受控位置。

```bash
# 预处理：输出目录可省略，默认为输入目录同级的 <name>_histeq
python src/batch_grayscale_histeq.py --image-root /path/to/faces --out-dir work/faces_histeq

# DINOv2 特征
python src/extract_features_dinov2.py --image-root work/faces_histeq --out-dir work/dinov2_cluster --model vitb14

# 连拍正样本对与投影头
python src/mine_burst_pairs.py --manifest work/dinov2_cluster/manifest.json --out-json work/dinov2_cluster/positive_pairs.json
python src/train_infonce_projector.py --work-dir work/dinov2_cluster --pairs-json work/dinov2_cluster/positive_pairs.json --out-dir work/dinov2_contrastive --epochs 300 --seed 42

# 两阶段聚类
python src/cluster_hdbscan_from_features.py --work-dir work/dinov2_contrastive --cluster-selection-epsilon 0.28 --min-cluster-size 2 --min-samples 1 --out-prefix contrastive_
python src/refine_noise_hdbscan.py --cluster-labels work/dinov2_contrastive/contrastive_cluster_labels.json --features-npy work/dinov2_contrastive/features.npy --out-dir work/refined --stage2-cse 0.18

# 导出质心库与查询匹配
python src/export_individual_library.py --cluster-labels work/refined/refined_cluster_labels.json --features-npy work/dinov2_contrastive/features.npy --out-dir work/individual_library
python src/match_library.py --queries work/query_features.npy --centroids work/individual_library/centroids.npy --label-order work/individual_library/individual_label_order.json --threshold 0.28
```

`extract_features_dinov2.py` 的 `torch.hub` 首次运行需联网获取 DINOv2 权重；聚类、质心导出与匹配只需 CPU。

## 验证范围与限制

- 已验证：合成数据的 HDBSCAN → 二次聚类 → 质心导出 → 匹配流程；所有脚本可编译，CLI 参数可解析。
- 未在本仓库重跑全量 450 张数据的特征提取、投影头训练和聚类；`results/` 为原项目留存产物的重新统计。
- 没有个体身份真值标签，不做准确率评估；候选标签数不代表真实个体数。
- 聚类参数在同一批数据上扫描选取，尚未进行多随机种子稳定性分析与独立验证集评估。
- 原始 DINOv2 与对比特征的存档参数未完全对齐；公平消融需要统一设置后重跑。
- 查询阈值 0.28 来自原项目记录，尚未进行阈值校准。

## 引用与许可

方法参考：

- Liu et al. *LoTE-Animal: A Long Time-span Dataset for Endangered Animal Behavior Understanding.* ICCV 2023.
- Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision.* arXiv:2304.07193, 2023.
- van den Oord et al. *Representation Learning with Contrastive Predictive Coding.* arXiv:1807.03748, 2018.
- Campello et al. *Density-Based Clustering Based on Hierarchical Density Estimates.* PAKDD 2013.

未附开放源代码许可证（All rights reserved）。相关工程仓库：[PandaPlatform](https://github.com/che-melsm/PandaPlantform)。
