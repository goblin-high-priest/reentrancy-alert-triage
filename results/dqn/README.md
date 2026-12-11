# DQN 初步实现

入口：analysis.ipynb 第 10 节。核心 dqn.py；训练与评估入口 run_dqn.py。

```bash
conda activate ie498
python run_dqn.py train --episodes 200
python run_dqn.py evaluate
```

使用 CPU、PyTorch 2.15.0。动作是报警模式，组内均匀选合约；奖励为选中后揭示的作者标签。665 个预定义可能模式通过共享网络编码，总计 3,905 个参数。状态包括可观察统计与剩余预算；无地址、源码或未审查标签作为网络输入。已空模式在选动作及目标 Q 计算时屏蔽。

原历史集内部按代码组固定 seed=498 分出 11,394 份训练（36 正例）、2,563 份验证（2 正例）。每个训练回合再对训练代码组做 50/50 支持/查询划分，查询标签不计入当回合初始统计。不同回合重复使用训练合约，不增加独立样本。

DQN 有经验回放、目标网络、Huber 损失、Adam、epsilon-greedy、梯度裁剪；gamma=1。固定训练 200 回合，每 40 回合验证，按三个预算和三个验证种子的平均发现数选检查点，并列取早者。训练阶段不读取外层评估文件。

## 输出

- inner_split.csv：历史集内部的按组训练/验证分区。
- selected_model.pt：仅网络参数；没有优化器和回放状态，不能直接恢复中断训练。
- training_log.csv、validation_log.csv：逐回合训练和检查点验证。
- training_metadata.json：训练配置、划分统计、模型选择规则、耗时和输入/代码/模型哈希。
- evaluation_summary.csv、evaluation_trace.csv：预算分别为 25/50/100 的五策略实验。DQN 不能用 100 步轨迹前缀代替预算更小的独立运行。
- evaluation_metadata.json：模型、输入和输出校验值，确保结果对应所选模型。
- training_curve.png、five_strategy_comparison.png：由 Notebook 生成。

评估阶段模型权重冻结，只更新已揭示的统计；所有策略都可用完整原历史集的标签统计。原评估池已被基础策略研究查看过，属于项目基准，不是新的盲测。验证仅 2 个正例且未做重复训练种子，不应据本轮成绩认定收敛或优越。

训练和评估分别覆盖同名文件；重新训练必须重新评估，防止旧成绩与新模型混用。

参考：https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html

## 本次实际运行

200 回合共 11,550 步、2,824 次梯度更新，CPU 耗时约 59 秒。验证选择第 40 回合模型，验证平均发现数 1.0；并列按预设规则取最早。DQN 在独立 25/50/100 预算实验中发现 5/5/6 个作者正例。训练看到 1,717 次正奖励是重复回合中的转移数，不是 1,717 个独立正例。
