# Resilient 3D Object Detection under LiDAR Beam Sparsity

> *Resilient 3D object detection under LiDAR beam sparsity: structured scan-line supervision and recall-preserving soft camera–LiDAR gating (PointPillars / SECONDNet, KITTI 3,769 frames, 3-seed).*
>
> 结构化扫描线监督（structured scan-line supervision）+ 零重训 Camera–LiDAR 软门控后融合（soft 2D–3D gating）。
> 基于 OpenPCDet，在 KITTI validation 全量 **3,769 帧**上完成 PointPillars / SECONDNet 双架构、3 种子（666/667/668）对称对照。

**状态**：会议投稿草稿（目标 IROS 2027 / IEEE ITSC 2027，截稿锚点 2027-03-01，以官网 CFP 为准）；尚未公开发布。

---

## 1. 研究问题

高线束激光雷达（HDL-64E）在降线束模拟（32 / 16 线）与距离衰减稀疏下，3D 目标检测（Car / Pedestrian / Cyclist）性能退化明显。本项目回答两个工程问题：

1. **训练侧**：均匀随机丢点（uniform dropout）修不好 3D 稀疏体素的周期性线束空洞；带结构化扫描线监督的混合增强（`A2_nofilter`）能否在不牺牲干净域性能的前提下挽回稀疏工况？
2. **后处理侧**：在零本地重训前提下，软置信度门控（`0.25 + 0.75·IoU·s`）相比裸分数、互斥温度缩放、硬 2D 剔除，如何在保留召回上限的同时压低误检与校准误差？

## 2. 主要结论（一句话版）

- 增益随稀疏程度放大：**16 线工况收益最大**，Clean-64 与 Range-Decay 下增益有限甚至持平。
- 架构不对称：同一策略在 3D 稀疏体素 **SECONDNet** 上收益约为 2D Pillar **PointPillars** 的 2–3 倍；PointPillars 在干净域 Cyclist 上存在预设权衡边界（已作为负结果如实披露）。
- 类别不对称：Pedestrian / Cyclist 点少易丢，是主要受益者；Car 基线高、增益最小。
- 软融合不砍召回上限：硬 2D 剔除会导致 Cyclist 最大召回坍塌约 −33~−35 pp，软门控完整保留候选排序。

### 关键数字（KITTI Moderate 3D AP_R40，3 种子 mean±SD）

| 架构 | 工况 | 类别 | Plain Raw | A2_nofilter | A2 + SoftFusion |
|---|---|---|---:|---:|---:|
| SECONDNet | 16-Beam | Car | 57.29±0.60 | 67.30±0.05 | 67.58±0.17 |
| SECONDNet | 16-Beam | Ped. | 19.23±1.70 | 46.45±0.60 | 48.47±0.08 |
| SECONDNet | 16-Beam | Cyc. | 27.06±1.04 | 44.27±0.53 | 46.69±1.07 |
| PointPillars | 16-Beam | Car | 55.18±0.60 | 64.83±0.18 | 64.99±0.25 |
| PointPillars | 16-Beam | Ped. | 18.37±1.36 | 43.59±0.82 | 46.76±0.33 |
| PointPillars | 16-Beam | Cyc. | 17.12±2.68 | 39.10±0.55 | 41.30±0.81 |

> 完整主结果见 `paper/tables/tab1_main_3769.tex`；消融见表 II / III；速度–精度 Pareto 见表 IV。上表 16-Beam 数字与 `results/tables/pp_summary_3seed.csv`、`results/tables/second_summary_3seed_3769.csv` 一致；逐种子明细回溯到 `results/raw_logs/`。
>
> 口径说明：`results/tables/pp_summary_3seed.csv` 中 `lidar16_fixed500` 为 500 帧抽样评测，而 `tab1` 的 16-Beam 列为全量 3,769 帧评测；两类口径不可混用，复现与核对时以 `paper/tables/tab1_main_3769.tex` 的全量数值为准。

## 3. 目录结构

```
LiDAR_Sparsity_Release/
├── README.md                     # 本文件：项目定位、结论、复现入口
├── docs/
│   ├── PAPER_3SEED_UPGRADE_LOG.md# 双架构 3 种子数字核对表（归档）
│   ├── RESUME_BULLETS.md         # 项目简历条目（归档）
│   ├── SMOKE_TEST_REPORT.md      # 干净环境冒烟测试记录
│   └── experiment_log/            # protocol.json / integrity / gate_decisions 原始记录
├── paper/                       # 论文稿（未投稿，已 .gitignore 暂不公开；接收后再解除跟踪）
├── configs/                      # 18 个模型训练/评测配置（PP/SECOND × 条件 × seed）
├── scripts/                     # 复现脚本：稀疏化、评测、聚合出表、出图
├── results/
│   ├── tables/                   # 汇总 CSV（逐种子、3 种子 mean±SD；论文 tex 表在本地 paper/）
│   ├── figures/                  # 论文图件源文件
│   └── raw_logs/                 # 各实验原始评测输出（AP、FP、召回、ECE、耗时）
├── assets/                       # 定性案例图（2D 软门控抑制行人/树丛 FP 拼图，可选）
└── checkpoints/                  # 训练权重说明：只存路径与哈希，不打包大文件
```

## 4. 实验设定（口径）

### 4.1 数据集与退化工况

- 数据集：KITTI validation，全量 **3,769 帧**（3,761 帧完整 64 线 + 8 帧不完整扫描，已做物理检查）。
- 工况：`Clean-64`、`32-Beam`、`16-Beam`、`Range-Decay`；另设 `Uniform-25%` 随机丢点作为对照。
- 线束模拟基于 HDL-64E 点云偏航角折回重建扫描行拓扑；这是对垂直线束间隔几何的受控抽样，不等同于真实 VLP-16 / HDL-32E 传感器数据（边界见论文 Limitations）。

### 4.2 模型与训练

- 架构：PointPillars（2D pillar）、SECONDNet（3D 稀疏体素）。
- 种子：666 / 667 / 668，双架构全对称 **18 个模型**；统一初始化、74,240 步（80 epoch）、末轮固定权重评测，**不做验证集择优**。
- 训练：AdamOneCycle，peak LR 0.003，batch 4，FP32，grad clip 10.0。
- 评测指标：KITTI Moderate 3D **AP_R40**（ IoU .7/.5/.5），原始分数，固定 score≥0.3 计数；3 种子样本 mean±SD（ddof=1）。

### 4.3 方法分组（arms）

| 分组 | 含义 |
|---|---|
| Plain Raw | 原始点云，无增强无后处理 |
| Dropout Raw | 均匀随机丢点，模拟稀疏（对照，非真实物理稀疏） |
| A2_nofilter | 结构化扫描线混合增强，保留全部 GT（不屏蔽 `<5` 点框） |
| A2 + SoftFusion | 上述重建特征 + 零重训 2D–3D 软门控融合 |

## 5. 复现步骤

### 5.1 目录与环境变量

脚本不写死绝对路径，通过环境变量定位框架源码、数据与各实验输出目录；未设置时回退到仓库父目录下的默认位置。

| 环境变量 | 含义 | 默认值（未设置时） |
|---|---|---|
| `OPENPCDET_ROOT` | OpenPCDet 框架源码根目录（含 `pcdet/`、`train_utils/`、`tools/`） | 仓库父目录 |
| `KITTI_ROOT` | KITTI 数据集根目录（含 `training/`、`testing/`、`ImageSets/`） | `$OPENPCDET_ROOT/data/kitti` |
| `PP_OUT` | PointPillars 本次实验输出目录 | `$OPENPCDET_ROOT/output/conference_pp_a2_3seed_20261215` |
| `SECOND_OUT` | SECONDNet 本次实验输出目录 | `$OPENPCDET_ROOT/output/conference_second_3seed_20261216` |
| `PREFLIGHT_OUT` | 预检查/基线配置与缓存目录 | `$OPENPCDET_ROOT/output/conference_preflight_20261213` |
| `STEP5_OUT` | 融合与速度评测目录（PP 侧） | `$OPENPCDET_ROOT/output/conference_step5_full3769_fusion_20261215` |
| `POST_OUT` | 后处理校准/特征目录 | `$OPENPCDET_ROOT/output/posthoc_calibration_20261212` |
| `BASE_OUT` / `PHYS_OUT` | 复制基线与物理稀疏评测目录（PP 侧对照引用） | `$OPENPCDET_ROOT/output/paired_replications_20261211`、`physical_sparsity_eval_20261212` |
| `WIN_OUT` | 跨文件系统镜像输出目录（可选）；留空则跳过镜像 | 不镜像 |
| `PAPER_SCRATCH` / `PAPER_MIRROR` | 论文草稿目录（回写图表用） | 本地 `paper/`（不随公开仓库跟踪） |

> 本仓库只归档流水线脚本、配置与结果；**OpenPCDet 框架本体**（`pcdet/`、`train_utils/`）与第三方依赖需按官方对应版本部署，可用 git submodule 引用。

### 5.2 安装依赖

```bash
# 建议 Python 3.8–3.10，PyTorch 版本匹配本机 CUDA
pip install -r requirements.txt
# spconv（SECONDNet 稀疏卷积）按 PyTorch/CUDA 版本安装对应 wheel
# OpenPCDet 本体按官方仓库安装并编译自定义算子
```

### 5.3 数据准备

1. 下载 [KITTI 3D Object Detection](http://www.cvlibs.net/datasets/kitti/eval_object.php) 数据，按 OpenPCDet 目录结构放入 `KITTI_ROOT`。
2. 运行 OpenPCDet 数据预处理，生成 `kitti_infos_train.pkl`、`kitti_infos_val.pkl`、`kitti_dbinfos_train.pkl`（及 `dbinfos5.pkl` 供 `<5` 点 GT 采样分支使用）。
3. 离线重建扫描行（ring_id）拓扑；预计算 GT 供体 ring_id 并写入数据库副本（逻辑见 `scripts/*/augmentation.py`、`common.py`）。

### 5.4 训练 / 推理 / 评测

1. **预检查**：`scripts/<arch>/test_prelaunch.py`（源码清单、配置、缓存一致性）。
2. **启动流水线**：`scripts/<arch>/launch.py`（内部调 `run_pipeline.py`）；或分步执行：
   - 训练：`train_arm.py`（80 epoch / 74,240 步，seed 666/667/668，三 arm）。
   - 推理：`infer.py`（PP）/ `infer_3d.py`（SECOND），全量 3,769 帧按工况注入冻结掩码。
   - 评测：`evaluate.py`（PP）/ `evaluate_3seed_full3769.py`（SECOND，含 2D 融合四基线与温度缩放）。
3. **出表/出图**：`report.py` / `report_and_update_paper.py` 生成汇总与误差棒图；论文图重绘用根目录 `scripts/redraw_fig3.py`、`redraw_fig4.py`（读取 `results/tables/`）。

### 5.5 论文编译（本地，不入库）

`paper/` 内用 pdfLaTeX（或 tectonic）编译：`main.tex` + `references.bib` + `tables/` + `figures/`；核查双栏页数、图表浮动与参考文献。论文稿已被 `.gitignore` 排除，未投稿前不随公开仓库发布；当前作者块为双盲占位，投稿前按目标会议规则替换。

### 5.6 结果对照口径

- 论文主表（`paper/tables/tab1_main_3769.tex`）为**全量 3,769 帧**评测。
- `results/tables/pp_summary_3seed.csv` 中 `lidar16_fixed500` 等 `*_fixed500` 为 **500 帧抽样**，不可与全量口径混用。
- 每个汇总数字应可回溯到 `results/raw_logs/` 对应逐种子明细。

### 5.7 冒烟测试（不依赖框架/数据）

隔离 venv 下验证文档、配置、结果数据与图件重绘自洽；详见 `docs/SMOKE_TEST_REPORT.md`。

```bash
python -m venv .smoke_test/venv
.smoke_test/venv/Scripts/python.exe -m pip install numpy matplotlib pandas scipy pyyaml tqdm
.smoke_test/venv/Scripts/python.exe .smoke_test/smoke_package.py   # 23 项一致性检查
.smoke_test/venv/Scripts/python.exe .smoke_test/smoke_figures.py  # 端到端重绘 fig3/4
```

> 训练/推理/评测主链路依赖 torch、spconv、OpenPCDet 与 KITTI 数据/权重，需在完整环境复跑，不在本测试覆盖范围。

## 6. 已知边界与负结果（如实披露）

- 3 个种子仅刻画初始化稳定性与样本 SD，**不构成渐近显著性检验**。
- 评测在已考察的 KITTI val 划分上完成，非全新盲测集。
- 供体 ring_id 在数据库放置下并非接收端射线追踪结果。
- PointPillars `A2_nofilter` 未通过预设 Clean-64 与 Uniform-25% Cyclist 门槛（Clean Cyclist −2.17 pp；叠加软融合后 −2.83 pp vs Plain）；该权衡保留在论文 Limitations 与结论中，不做隐瞒。
- 2D 检测器使用 torchvision 官方 MobileNetV3-FasterRCNN（4 个同框架变体公平对比），COCO 无原生 Cyclist 类，`person+bicycle` 几何配对存在约 40% 漏配；原生带 Cyclist 类的 KITTI 2D 检测器是后续工程方向。

## 7. 当前状态与待办

- [x] 归集各 `OpenPCDet_conference_*` 目录最终结果到 `results/`，保证表格数字可回溯原始日志。
- [x] 归集 `configs/` 与 `scripts/`，路径改为环境变量，补 `requirements.txt` 与复现说明。
- [ ] 补全 `checkpoints/` 权重路径与哈希（或明确不随仓库分发）。
- [ ] 本地/Overleaf 编译 `paper/main.tex`，导出正式 PDF，核对页数与排版。
- [ ] 按目标会议双盲规则处理作者块与单位（当前为占位）。
- [ ] 择 1–2 张最有代表性的定性案例图放入 `assets/`。
- [ ] 干净环境冒烟：按第 5 节跑通一条最小评测链路，验证复现命令可执行。
- [ ] 会议接收后再考虑预印本公开；此前不挂 arXiv。

## 8. 相关文档

- `docs/PAPER_3SEED_UPGRADE_LOG.md`：SECONDNet 3 种子逐工况数字核对表。
- `docs/RESUME_BULLETS.md`：可直接用于简历的量化项目条目与面试问答。
- `docs/SMOKE_TEST_REPORT.md`：干净环境冒烟测试记录与未覆盖项。
- 写作策略与审稿问答手册（`OUTLINE_AND_STRATEGY.md`）在本地 `paper/`，不随公开仓库发布。
