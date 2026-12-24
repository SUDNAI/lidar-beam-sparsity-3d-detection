# checkpoints/

训练得到的模型权重体积大，**不随本包打包**；此处只记录权重的存放位置、SHA256 与对应配置。

## 待归集（占位）

| 架构 | arm | seed | 权重路径 | SHA256 | 配置 |
|---|---|---|---|---|---|
| PointPillars | plain | 666/667/668 | _待补_ | _待补_ | `configs/` |
| PointPillars | uniform_dropout | 666/667/668 | _待补_ | _待补_ | `configs/` |
| PointPillars | A2_nofilter | 666/667/668 | _待补_ | _待补_ | `configs/` |
| SECONDNet | S0_plain | 666/667/668 | _待补_ | _待补_ | `configs/` |
| SECONDNet | S1_uniform_dropout | 666/667/668 | _待补_ | _待补_ | `configs/` |
| SECONDNet | S2_A2_nofilter | 666/667/668 | _待补_ | _待补_ | `configs/` |

> 仅保留末轮（epoch 80）权重，不做验证集择优；初始权重哈希见 `../docs/experiment_log/*_protocol.json` 的 `expected_initial_hashes`。
