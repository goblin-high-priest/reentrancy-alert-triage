# L2 逻辑回归、XGBoost 与七策略初步对比

在 ie498 环境的项目目录运行：

```bash
python run_supervised.py train
python run_supervised.py evaluate
```

**Mac 兼容性：XGBoost 与 PyTorch 不要在同一进程中训练或推理。** 当前安装的两个库链接不同 OpenMP 运行库，混合使用曾导致崩溃。这里采用独立脚本进程；在加载 torch 的进程中尝试加载 XGBoost 会先收到清楚的错误提示。Notebook 第 11 节只读取文件。

## 训练协议

六个扫描器的 0/1/N/A 各做三列 one-hot，共 18 列，固定顺序保存在 metadata。模型没有地址或代码组特征。N/A 是单独状态，不作为 0 或数值大小处理。

内部按组分区与 DQN 一致：训练 11,394 份/36 正例，验证 2,563 份/2 正例。L2 LR 比较 C=.01/.1/1/10；XGB 固定 100 树、学习率 .05、reg_lambda=10，只比较深度 1/2/3。以三个审查预算和三个预设种子的验证平均发现数选参数，并列取列表首项。所有候选都打平，因此选择 C=.01、深度 1。不能据此认为充分验证了最优参数。

选定后在完整原历史集 13,957 份/38 正例上重训并冻结，训练阶段不读取外层评估数据。不做类别权重或过采样，不用 0.5 阈值筛选。预测概率输出作为固定排序分数，尚未验证概率校准。同分模式先均匀选组，再均匀选组内合约。

## 文件

- inner_split.csv：历史内部按组分区。
- logistic_l2.joblib、xgboost.json：最终全历史重训模型。
- training_metadata.json：特征顺序、参数表、选定参数、版本和模型/数据/代码哈希。
- validation_summary.csv、validation_details.csv：内部验证结果。
- feature_effects.csv：LR 系数与 XGB 特征重要性；不是因果效应。
- seven_strategy_trace.csv、seven_strategy_summary.csv：七策略实际记录与汇总。
- evaluation_metadata.json：原五策略数据/模型/结果校验、两种新模型校验、合并结果校验。
- seven_strategy_comparison.png：Notebook 生成的七策略图。

为了避免混合原生库，评估脚本运行两种监督模型，并校验复用 results/dqn/ 中旧五策略的实际轨迹。只有历史/评估输入、DQN 模型、种子、预算和输出校验全部一致才合并；不是新生成或修改旧策略成绩。

本次 25/50/100 次发现数：random 0/0/0，static 3/6/6，greedy 4/5/5，thompson 3/5/6，dqn 5/5/6，logistic_l2 4/4/6，xgboost 4/4/5。仅单次已查看过的外层基准，不能据此判断总体优劣。深度 1 的 XGB 是加性树桩模型，不应宣称展示了高阶交互收益。

训练覆盖同名模型，之后必须重新评估；不可信的外部 joblib 文件不要替换本地已校验模型。
