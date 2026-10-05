# Extended baseline comparison

PMData 的三个目标和 LifeSnaps 的两个目标。新增六个版本，共 30 个目标×方法结果；旧 CART 和 Agent 结果未改。

主表每格为 **按人等权声明内正确率（覆盖人数/总人数）**。—表示验证选中了常数/全弃答模型，因此没有方向声明，正确率未定义。

| 方法 | PMData stress | PMData mood | PMData readiness | LifeSnaps valence | LifeSnaps tiredness |
|---|---:|---:|---:|---:|---:|
| CART regression | — (0/16) | — (0/16) | — (0/16) | 58.63% (16/33) | 40.22% (17/33) |
| Ridge regression | 52.97% (16/16) | 50.80% (16/16) | 55.29% (16/16) | 53.22% (33/33) | 52.61% (33/33) |
| Multilevel ridge regression | 53.74% (16/16) | 51.11% (16/16) | 53.47% (16/16) | 52.29% (33/33) | 49.95% (33/33) |
| APFL regression | — (0/16) | — (0/16) | 53.46% (16/16) | 50.31% (33/33) | — (0/33) |
| CART pairwise | 50.33% (16/16) | 51.20% (16/16) | 55.07% (16/16) | 61.06% (33/33) | 51.68% (30/33) |
| Ridge pairwise | 51.05% (16/16) | 49.36% (16/16) | 55.34% (16/16) | 52.99% (33/33) | 53.37% (33/33) |
| Multilevel ridge pairwise | 52.13% (16/16) | 49.95% (16/16) | 55.79% (16/16) | 53.16% (33/33) | 50.83% (33/33) |
| APFL pairwise | 52.56% (15/16) | 49.87% (15/16) | 55.75% (15/16) | 48.84% (33/33) | 50.33% (33/33) |
| Agent (explanations) | 55.34% (13/16) | 53.95% (13/16) | 56.66% (15/16) | 60.71% (17/33) | 51.97% (19/33) |

## 实现与选模

- Ridge：人群共享线性系数，L2 收缩；配对版是 -1/+1 最小二乘分类。
- Multilevel ridge：共享截距/斜率，加收缩后的个人截距/斜率。分层指个体嵌套在人群中的多层结构；两个收缩强度由验证选定。
- APFL：按 [Deng et al. (2020)](https://arxiv.org/abs/2003.13461) 的参数混合目标和局部下降算法实现，一个人一个客户端，16 单元隐层，个人混合权重只用训练数据学习；在单机上模拟联邦优化。
- 特征沿用 CART 的 87/113 列及其冻结编码器，额外的数值缩放只在训练数据上拟合。回归按验证 MSE 选模；配对按验证等人权重全对比超额选模，并选择弃答阈值。
- Agent 沿用当前论文规则：只交付解释卡；本人训练交叉拟合与验证方向均为正；无人群后验门槛；嵌套读法。
- 所有方法评估相同的个人测试日。覆盖包含两个口径：是否获得声明的人数，以及每人全部测试对子中被声明的比例。

## 全部指标

| 数据集 | 目标 | 方法 | 等权正确率 | 人数覆盖 | 等权对子覆盖 | 合并对子覆盖 | 正/负/平人数 |
|---|---|---|---:|---:|---:|---:|---:|
| pmdata | stress | CART regression | — | 0/16 | 0.00% | 0.00% | 0/0/0 |
| pmdata | stress | Ridge regression | 52.97% | 16/16 | 99.73% | 99.90% | 9/6/1 |
| pmdata | stress | Multilevel ridge regression | 53.74% | 16/16 | 99.73% | 99.90% | 11/4/1 |
| pmdata | stress | APFL regression | — | 0/16 | 0.00% | 0.00% | 0/0/0 |
| pmdata | stress | CART pairwise | 50.33% | 16/16 | 84.34% | 87.39% | 9/5/2 |
| pmdata | stress | Ridge pairwise | 51.05% | 16/16 | 99.73% | 99.90% | 7/7/2 |
| pmdata | stress | Multilevel ridge pairwise | 52.13% | 16/16 | 99.73% | 99.90% | 9/6/1 |
| pmdata | stress | APFL pairwise | 52.56% | 15/16 | 93.48% | 92.18% | 8/6/1 |
| pmdata | stress | Agent (explanations) | 55.34% | 13/16 | 40.41% | 42.60% | 9/3/1 |
| pmdata | mood | CART regression | — | 0/16 | 0.00% | 0.00% | 0/0/0 |
| pmdata | mood | Ridge regression | 50.80% | 16/16 | 99.73% | 99.90% | 7/7/2 |
| pmdata | mood | Multilevel ridge regression | 51.11% | 16/16 | 99.73% | 99.90% | 7/7/2 |
| pmdata | mood | APFL regression | — | 0/16 | 0.00% | 0.00% | 0/0/0 |
| pmdata | mood | CART pairwise | 51.20% | 16/16 | 56.21% | 57.06% | 10/3/3 |
| pmdata | mood | Ridge pairwise | 49.36% | 16/16 | 99.73% | 99.90% | 7/6/3 |
| pmdata | mood | Multilevel ridge pairwise | 49.95% | 16/16 | 99.73% | 99.90% | 7/7/2 |
| pmdata | mood | APFL pairwise | 49.87% | 15/16 | 93.48% | 92.18% | 7/6/2 |
| pmdata | mood | Agent (explanations) | 53.95% | 13/16 | 38.62% | 40.47% | 8/4/1 |
| pmdata | readiness | CART regression | — | 0/16 | 0.00% | 0.00% | 0/0/0 |
| pmdata | readiness | Ridge regression | 55.29% | 16/16 | 99.73% | 99.90% | 8/7/1 |
| pmdata | readiness | Multilevel ridge regression | 53.47% | 16/16 | 99.73% | 99.90% | 10/5/1 |
| pmdata | readiness | APFL regression | 53.46% | 16/16 | 99.73% | 99.90% | 7/8/1 |
| pmdata | readiness | CART pairwise | 55.07% | 16/16 | 95.82% | 98.30% | 11/4/1 |
| pmdata | readiness | Ridge pairwise | 55.34% | 16/16 | 99.73% | 99.90% | 10/5/1 |
| pmdata | readiness | Multilevel ridge pairwise | 55.79% | 16/16 | 99.73% | 99.90% | 10/5/1 |
| pmdata | readiness | APFL pairwise | 55.75% | 15/16 | 93.48% | 92.18% | 10/4/1 |
| pmdata | readiness | Agent (explanations) | 56.66% | 15/16 | 42.91% | 45.36% | 10/5/0 |
| lifesnaps | valence | CART regression | 58.63% | 16/33 | 20.56% | 20.07% | 9/4/3 |
| lifesnaps | valence | Ridge regression | 53.22% | 33/33 | 99.38% | 99.45% | 18/12/3 |
| lifesnaps | valence | Multilevel ridge regression | 52.29% | 33/33 | 99.38% | 99.45% | 21/10/2 |
| lifesnaps | valence | APFL regression | 50.31% | 33/33 | 99.44% | 99.50% | 17/12/4 |
| lifesnaps | valence | CART pairwise | 61.06% | 33/33 | 47.38% | 48.81% | 22/9/2 |
| lifesnaps | valence | Ridge pairwise | 52.99% | 33/33 | 99.38% | 99.45% | 20/10/3 |
| lifesnaps | valence | Multilevel ridge pairwise | 53.16% | 33/33 | 99.38% | 99.45% | 21/10/2 |
| lifesnaps | valence | APFL pairwise | 48.84% | 33/33 | 99.38% | 99.45% | 15/15/3 |
| lifesnaps | valence | Agent (explanations) | 60.71% | 17/33 | 24.37% | 28.60% | 13/3/1 |
| lifesnaps | tiredness | CART regression | 40.22% | 17/33 | 14.86% | 14.57% | 5/12/0 |
| lifesnaps | tiredness | Ridge regression | 52.61% | 33/33 | 99.38% | 99.45% | 19/9/5 |
| lifesnaps | tiredness | Multilevel ridge regression | 49.95% | 33/33 | 99.38% | 99.45% | 16/14/3 |
| lifesnaps | tiredness | APFL regression | — | 0/33 | 0.00% | 0.00% | 0/0/0 |
| lifesnaps | tiredness | CART pairwise | 51.68% | 30/33 | 57.75% | 61.00% | 15/13/2 |
| lifesnaps | tiredness | Ridge pairwise | 53.37% | 33/33 | 99.38% | 99.45% | 20/10/3 |
| lifesnaps | tiredness | Multilevel ridge pairwise | 50.83% | 33/33 | 99.38% | 99.45% | 16/14/3 |
| lifesnaps | tiredness | APFL pairwise | 50.33% | 33/33 | 99.38% | 99.45% | 19/11/3 |
| lifesnaps | tiredness | Agent (explanations) | 51.97% | 19/33 | 26.59% | 30.66% | 9/7/3 |

## 验证选择的配置

| 数据集/目标 | 方法 | 配置 | 配对弃答阈值 |
|---|---|---|---:|
| pmdata/stress | Ridge regression | `{"lambda_global": 10.0}` | None |
| pmdata/stress | Multilevel ridge regression | `{"lambda_global": 10.0, "lambda_personal": 100.0}` | None |
| pmdata/stress | APFL regression | `{"null": true}` | None |
| pmdata/stress | Ridge pairwise | `{"lambda_global": 1.0}` | 0.0 |
| pmdata/stress | Multilevel ridge pairwise | `{"lambda_global": 1.0, "lambda_personal": 100.0}` | 0.0 |
| pmdata/stress | APFL pairwise | `{"learning_rate": 0.01, "weight_decay": 0.001, "round": 200, "hidden": 16}` | 0.0 |
| pmdata/mood | Ridge regression | `{"lambda_global": 10.0}` | None |
| pmdata/mood | Multilevel ridge regression | `{"lambda_global": 100.0, "lambda_personal": 10.0}` | None |
| pmdata/mood | APFL regression | `{"null": true}` | None |
| pmdata/mood | Ridge pairwise | `{"lambda_global": 100.0}` | 0.0 |
| pmdata/mood | Multilevel ridge pairwise | `{"lambda_global": 1.0, "lambda_personal": 10.0}` | 0.0 |
| pmdata/mood | APFL pairwise | `{"learning_rate": 0.05, "weight_decay": 0.01, "round": 100, "hidden": 16}` | 0.0 |
| pmdata/readiness | Ridge regression | `{"lambda_global": 100.0}` | None |
| pmdata/readiness | Multilevel ridge regression | `{"lambda_global": 100.0, "lambda_personal": 10.0}` | None |
| pmdata/readiness | APFL regression | `{"learning_rate": 0.01, "weight_decay": 0.01, "round": 100, "hidden": 16}` | None |
| pmdata/readiness | Ridge pairwise | `{"lambda_global": 100.0}` | 0.0 |
| pmdata/readiness | Multilevel ridge pairwise | `{"lambda_global": 100.0, "lambda_personal": 100.0}` | 0.0 |
| pmdata/readiness | APFL pairwise | `{"learning_rate": 0.01, "weight_decay": 0.01, "round": 200, "hidden": 16}` | 0.0 |
| lifesnaps/valence | Ridge regression | `{"lambda_global": 1.0}` | None |
| lifesnaps/valence | Multilevel ridge regression | `{"lambda_global": 1.0, "lambda_personal": 10.0}` | None |
| lifesnaps/valence | APFL regression | `{"learning_rate": 0.01, "weight_decay": 0.01, "round": 25, "hidden": 16}` | None |
| lifesnaps/valence | Ridge pairwise | `{"lambda_global": 1.0}` | 0.0 |
| lifesnaps/valence | Multilevel ridge pairwise | `{"lambda_global": 1.0, "lambda_personal": 100.0}` | 0.0 |
| lifesnaps/valence | APFL pairwise | `{"learning_rate": 0.01, "weight_decay": 0.01, "round": 100, "hidden": 16}` | 0.0 |
| lifesnaps/tiredness | Ridge regression | `{"lambda_global": 10.0}` | None |
| lifesnaps/tiredness | Multilevel ridge regression | `{"lambda_global": 100.0, "lambda_personal": 100.0}` | None |
| lifesnaps/tiredness | APFL regression | `{"null": true}` | None |
| lifesnaps/tiredness | Ridge pairwise | `{"lambda_global": 100.0}` | 0.0 |
| lifesnaps/tiredness | Multilevel ridge pairwise | `{"lambda_global": 100.0, "lambda_personal": 100.0}` | 0.0 |
| lifesnaps/tiredness | APFL pairwise | `{"learning_rate": 0.05, "weight_decay": 0.01, "round": 25, "hidden": 16}` | 0.0 |

## 核对

10 项单元测试通过。30 个新增结果均从保存的日预测/配对预测独立重算胜平负，核对验证最优选择、冻结模型哈希、序列化回放及计分；原 CART 分割、编码器和结果哈希保持一致。所有计算在本机依次运行，每个任务限一个 CPU 核，无模型 API 调用。

运行协议和代码：[PROTOCOL.md](../../extended_baselines/PROTOCOL.md)、[run.py](../../extended_baselines/run.py)、[models.py](../../extended_baselines/models.py)、[apfl.py](../../extended_baselines/apfl.py)。

完整机器可读结果：[comparison.json](comparison.json)。审计与环境版本：[audit.json](audit.json)。
