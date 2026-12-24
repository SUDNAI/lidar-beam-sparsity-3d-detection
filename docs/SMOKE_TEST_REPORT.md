# 冒烟测试记录（2026-12-24）

在隔离 venv（Python 3.13，仅装 numpy/matplotlib/pandas/scipy/pyyaml/tqdm，**未装 torch / spconv / OpenPCDet**）下执行。

## 已通过

| 检查项 | 结果 |
|---|---|
| 图件脚本 `redraw_fig3/4.py` 端到端重绘 | ✅ 输入 CSV/JSON 经相对路径解析成功，断言全部通过（16 线 AP、总耗时与预期一致），PNG 正常输出到 `paper/figures/` |
| 4 份架构/数据集 YAML 解析 | ✅ 无语法错误 |
| 2 份 A2 有效配置 JSON 解析、关键字段齐全 | ✅ |
| 10 份结果 CSV 非空、表头完整（162/144/96 等行） | ✅ |
| 全部 `.py` 脚本 AST 语法解析 | ✅ |
| 论文 tex 引用的图件均存在 | ✅ |
| 结果回溯：fig3/4 源数据在 `results/tables/` 可达 | ✅ |

**汇总：23 项一致性检查，0 失败。**

## 测试中发现并已修复的问题

1. **图件输出目录错误**：`redraw_fig3/4.py` 原输出到仓库根 `figures/`（`PAPER_DIR / 'figures'`），已改为 `paper/figures/`；误生成的根目录 `figures/` 已删除，重跑后图件正确落位并同步到 `results/figures/`。
2. **冒烟测试脚本里 PP 原始日志文件名与实际不符**：`pp_per_seed_metrics.csv` 实际为 `pp_per_condition_metrics.csv`，已修正测试清单。
3. **`.smoke_test/`（241.6 MB venv）未被 gitignore 覆盖**：已补 `.smoke_test/` 规则，避免 venv 入库。

## 未覆盖（受框架/数据/权重限制，干净环境无法跑）

- **训练 / 推理 / 评测主链路**：`common.py`、`train_arm.py` 等在模块加载时即 `import torch`、`import pcdet`，并读取框架 `physical_common.py` 等；隔离环境无 torch/OpenPCDet，**只能做语法解析，无法导入执行**。这部分需在装好框架、KITTI 数据与权重的环境中复跑。
- 缺 `OPENPCDET_ROOT` 时，PP `common.py` 回退到仓库父目录，指向不存在的 `output/physical_sparsity_eval_...`，属预期的框架缺口，不是脚本错误。
- 2D 检测器权重（torchvision MobileNetV3-FasterRCNN/SSDLite）首次运行联网下载，未在本测试中验证。
- 论文 LaTeX 编译未在本机执行（需 pdfLaTeX/tectonic）。

## 复现本测试

```bash
python -m venv .smoke_test/venv
.smoke_test/venv/Scripts/python.exe -m pip install numpy matplotlib pandas scipy pyyaml tqdm
.smoke_test/venv/Scripts/python.exe .smoke_test/smoke_package.py
.smoke_test/venv/Scripts/python.exe .smoke_test/smoke_figures.py
```

## 结论

**非框架部分（文档、配置、结果数据、图件重绘、脚本语法）在干净环境自洽可用；框架相关训练/评测链路需待完整环境部署后再验证。** 可在此基础上初始化本地仓库；公开 remote 前仍建议补：框架依赖版本锁定、权重获取方式、LaTeX 编译验证。
