# 固定划分与模型：100 个选择种子

预先固定种子 0—99，七种策略各在预算 25、50、100 下从头运行。模型没有重训、参数没有改动，共 2,100 局、122,500 步。

```bash
python run_repeated.py prepare
python run_repeated.py worker --family baseline
python run_repeated.py worker --family supervised
python run_repeated.py worker --family dqn
python run_repeated.py summarize
```

三个 worker 可以独立进程并行，全部完成后再 summarize。不要在任务运行中重复 prepare。各阶段覆盖同名本轮文件，不改原单次实验或模型。

## 文件

- protocol.json：事先记录种子、预算、统计方案和冻结数据/模型/代码哈希。
- baseline/supervised/dqn_trace.csv.gz：每次审查的完整记录。使用 pandas.read_csv 可直接读取压缩文件。
- 各 family_runs.csv 和 metadata.json：逐局结果、耗时、校验值。
- all_runs.csv：2,100 行逐局结果。
- summary.csv：均值、样本标准差、中位数、范围和种子经验百分位。
- paired_vs_static.csv：同预算同 seed 编号相对静态的平均差值与胜/平/负。
- finding_distribution.csv：每个方法/预算发现0—8个正例的运行次数。
- trajectory_variation.csv：每组有100条不同地址顺序，排除把重复结果误当不同运行的疑虑。
- analysis_metadata.json：完整性、seed42回归验证、输出校验。
- selection_variability.png：Notebook 第12节生成；点为均值、线为种子经验5—95百分位，不是泛化置信区间。

## 结果

平均发现数（25/50/100）：随机0/.01/.05，静态3.26/6/6，贪心4.03/5.34/5.75，Thompson3.07/5.32/5.83，DQN5/5/6，LR4/4/6，XGB4/4/5.07。

25预算下DQN对静态99胜1平；50预算静态平均最高；100预算静态、DQN、LR均每次6个。Thompson在100预算9次7个、65次6个、26次5个，均值低于静态。

## 解释边界

这仅是固定模型、同一评估池8个作者正例下的选择随机性。没有更换数据划分或DQN训练种子，不代表100批独立数据。不报告跨数据泛化置信区间或总体算法优劣。相同seed编号只是配对索引，各算法消费随机数方式不同。

随机选择理论期望为预算*8/7255。本轮经验均值偏低是有限随机重复的结果，不能把它当作真正的零风险基线。

计算进程分别约34.1、22.4、34.7秒，并行主体约35秒；代码编写、检查和图表整理另计。
