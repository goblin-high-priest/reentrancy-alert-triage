# 四策略初步对比

在 ie498 环境和项目目录运行 `python run_baselines.py --include-thompson`，或从头运行 analysis.ipynb 第 9 节（依赖前面初始化）。同名结果文件会覆盖。

默认种子 42、Beta(1,1)，使用已固定的按代码组划分。25/50 次指标为预算无关策略 100 步轨迹的前缀。

- trace.csv：四种策略各 100 步，记录选中后的标签、累计发现数和选择诊断。
- summary.csv：25/50/100 次汇总。
- metadata.json：版本、划分、先验、种子和输入/输出/代码校验值。
- curve.png：Notebook 生成的单次曲线，没有置信区间。

Thompson 每轮对各可选模式抽一个 Beta 样本，取最大者，再均匀抽组内合约。正例更新 alpha，负例更新 beta。sampled_score 是本轮实际样本，score_before/after 是均值。后验参数保存在 posterior_alpha_before/beta_before。

selected_outside_current_mean_top 表示选组偏离当前均值最高集合，不表示探索有效；TS 的 selected_outside_initial_top 同时受抽样和反馈影响。feedback_changed_top_set 仅指均值排序变化。

25/50/100 次发现数：random 0/0/0，static 3/6/6，greedy 4/5/5，thompson 3/5/6。这里只是单次初步实验，发现指作者正标签，不是我们独立验证的可利用漏洞。重复划分、种子和先验敏感性尚未完成。
