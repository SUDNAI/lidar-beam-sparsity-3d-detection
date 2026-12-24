# configs/

PointPillars / SECONDNet 训练与评测配置。仓库内保留 **基础架构 yaml** 与 **A2 结构化增强的有效配置快照**；各 arm / seed 不单独复制 yaml，差异由启动脚本与种子控制（见下）。

## 文件清单

| 文件 | 作用 | 对应 arm |
|---|---|---|
| `pointpillar.yaml` | PointPillar 基线架构（无随机丢点、无结构化增强） | PP Plain Raw |
| `pointpillar_dropout.yaml` | PointPillar + `random_point_dropout`（P=0.5，keep [0.25,1.0]，seed 20261211） | PP Uniform Dropout Raw |
| `second.yaml` | SECONDNet 3D 稀疏体素基线架构 | SECOND S0_plain / S1_uniform_dropout / S2_A2_nofilter 共用 |
| `dataset_configs/kitti_dataset.yaml` | KITTI 数据路径、划分、点特征编码、体素化（被上面三份 `_BASE_CONFIG_` 引用） | 全部 |
| `effective_configs/seed667_A2_nofilter_effective_config.json` | PP A2_nofilter 训练时落地的完整有效配置快照（含 DB 信息路径、点云范围、增强清单） | PP A2_nofilter |
| `effective_configs/seed668_A2_nofilter_effective_config.json` | 同上，seed 668 | PP A2_nofilter |

## arm 与架构对照（18 模型）

| 架构 | arm（protocol） | 配置入口 | 说明 |
|---|---|---|---|
| PointPillars | plain | `pointpillar.yaml` | 原始点云，无额外丢弃/增强分支 |
| PointPillars | uniform_dropout | `pointpillar_dropout.yaml` | 均匀随机丢点对照 |
| PointPillars | A2_nofilter | `pointpillar.yaml` + 结构化增强代码 | 混合增强（50% Clean / 25% Uniform / 12.5% 32线 / 12.5% 16线），保留全部 GT；有效配置见 `effective_configs/` |
| SECONDNet | S0_plain | `second.yaml` | 基线 |
| SECONDNet | S1_uniform_dropout | `second.yaml` + 随机丢点分支 | 均匀丢点对照 |
| SECONDNet | S2_A2_nofilter | `second.yaml` + 结构化增强代码 | 结构化扫描线监督 |

## 关键超参（来自 protocol.json，与 yaml 一致）

- 训练：80 epoch / 74,240 步，batch 4，AdamOneCycle，peak LR 0.003，weight decay 0.01，grad clip 10.0，FP32。
- 体素化：PointPillars voxel [0.16, 0.16, 4]，32 点/体素；SECONDNet 0.1 m 体素（数据集配置内）。
- 评测：AP_R40，IoU Car .7 / Ped·Cyc .5，score≥0.3，末轮（epoch 80）固定权重，不做验证集择优。

## 重要说明（复现时必读）

1. **A2 结构化增强不在 yaml 里**：扫描线（ring_id）预计算、供体 GT 采样、32/16 线结构化混合、临时第 5 维剥离等逻辑实现在 `scripts/augmentation.py` / `common.py` / `train_arm.py`，yaml 只承载网络结构与优化超参；`effective_configs/*.json` 是训练进程落地后的完整快照，可据此核对最终生效配置。
2. **路径已相对化**：快照原记录的 Linux 容器绝对路径已替换为相对占位（`.` 表示 OpenPCDet 根目录）；`DB_INFO_PATH` 指向框架输出 cache，本地复现需按本机 `KITTI_ROOT` / `OPENPCDET_ROOT` 调整。
3. **SECONDNet 未留存独立 yaml 快照**：其 `second.yaml` 与 preflight 目录哈希一致（SHA256 相同），三个 arm 共用该架构配置，退化分支由启动脚本注入；如需 S2 有效配置快照，可在复现训练时按 PP 的 `effective_config.json` 方式补存。
4. 基线 `cfgs/kitti_models/*.yaml` 对应 OpenPCDet 官方 stock 配置；本包未复制完整源码，仅归档配置与评测口径。
