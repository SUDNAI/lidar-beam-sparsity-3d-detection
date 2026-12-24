# scripts/

训练、推理、评测、聚合出表/出图脚本。两架构脚本大部分**互不相同**（架构与分支逻辑不同），按 `pp/` 与 `second/` 分开归档；仅 `metric_reference_snapshot.py` 两版哈希一致。

## 目录

```
scripts/
├── pp/                 # PointPillars 流水线（seeds 666/667/668 × plain / uniform_dropout / A2_nofilter）
├── second/             # SECONDNet 流水线（seeds 666/667/668 × S0_plain / S1_uniform_dropout / S2_A2_nofilter）
├── redraw_fig3.py      # 重绘 Fig.3 速度–精度 Pareto（论文图，与架构脚本无关）
└── redraw_fig4.py      # 重绘 Fig.4 干净域 Cyclist 恢复（论文图）
```

## PointPillars（`pp/`）

| 脚本 | 职责 | 阶段 |
|---|---|---|
| `common.py` | 共享常量、路径注册表、投影与 I/O/哈希辅助函数 | 公共依赖 |
| `augmentation.py` | 扫描行（ring_id）展开、32/16 线结构化混合、供体 GT 采样、临时第 5 维剥离 | 训练数据增强 |
| `train_arm.py` | 单 arm 串行训练器（80 epoch / 74,240 步），含 RNG 快照、原子 checkpoint、有效配置落盘 | 训练 |
| `infer.py` | 股票 KittiDataset 在全量 3,769 帧上的 3D 推理，按工况注入冻结掩码 | 推理 |
| `evaluate.py` | 3 种子 × 3 arm 对称评测（AP_R40、FP@Recall、召回、ECE），IoU 重叠缓存与校验 | 评测聚合 |
| `report.py` | 运行状态与最终 3 种子报告、训练曲线图生成 | 报告 |
| `verify.py` | 终稿完整性校验（采样流签名、GT 未被过滤、帧/点数一致性） | 校验 |
| `metric_reference_snapshot.py` | 指标参考快照（Keval/IoU 计算封装） | 公共依赖 |
| `run_pipeline.py` | 串行协调器：667 → 668 训练 → 统一评测 → 报告/校验 | 流水线调度 |
| `launch.py` |  detached 启动器（预检查通过后拉起 `run_pipeline.py`） | 流水线调度 |
| `test_prelaunch.py` | 上线前冒烟/预检查（源码清单、配置、缓存一致性） | 校验 |
| `export_review.py` | 状态镜像与导出审查（供 Windows 侧回看） | 导出 |

## SECONDNet（`second/`）

| 脚本 | 职责 | 阶段 |
|---|---|---|
| `common.py` | 共享常量、注册表、投影与 I/O 辅助（SECOND 版，路径/组别常量不同） | 公共依赖 |
| `augmentation.py` | 结构化扫描线增强（SECOND 版，3D 体素分支适配） | 训练数据增强 |
| `train_arm.py` | 单 arm 串行训练器（80 epoch），RNG 快照与原子 checkpoint | 训练 |
| `infer_3d.py` | 全量 3,769 帧 3D 推理，6 个新模型 × 4 工况 | 推理 |
| `evaluate_3seed_full3769.py` | 全量 3,769 帧 3 种子评测，含 2D 融合与基线（Raw / TempScale_OOF / HardVeto_2D / SoftFusion_2D）、温度缩放拟合、ECE | 评测聚合 |
| `report_and_update_paper.py` | 生成 3 种子报告、双架构误差棒图，并回写论文 LaTeX 表格 | 报告/出表 |
| `verify.py` | 终稿完整性校验 | 校验 |
| `metric_reference_snapshot.py` | 指标参考快照（与 PP 版 **IDENTICAL**） | 公共依赖 |
| `run_pipeline.py` | 流水线协调器 | 流水线调度 |
| `launch.py` | detached 启动器 | 流水线调度 |
| `test_prelaunch.py` | 预检查 | 校验 |
| `export_review.py` | 状态镜像与导出审查 | 导出 |

## 复现入口（占位）

1. 部署 OpenPCDet 源码与 KITTI 数据，路径通过环境变量配置（见仓库 README 5.1 节），不使用任何写死的机器绝对路径。
2. 预检查：`test_prelaunch.py` → 启动：`launch.py`（内部调 `run_pipeline.py`）。
3. 训练：`train_arm.py`；推理：`infer.py` / `infer_3d.py`；评测：`evaluate.py` / `evaluate_3seed_full3769.py`。
4. 出表/出图：`report.py` / `report_and_update_paper.py`；论文图重绘：根目录 `redraw_fig3.py`、`redraw_fig4.py`。

## 注意事项

- 脚本内硬编码了输出目录、种子清单（666/667/668）、arm 名与工况分组；复现新数据时需同步改 `common.py` 顶部常量。
- 两架构 `common.py / augmentation.py / train_arm.py / launch.py / run_pipeline.py / verify.py / test_prelaunch.py / export_review.py` 哈希**不同**，不要跨架构混用；`metric_reference_snapshot.py` 可通用。
- 本包只归档流水线与评测脚本，不含 OpenPCDet 框架源码（`pcdet/`、`train_utils/`）与第三方依赖；后者按 OpenPCDet 官方仓库对应版本部署。
