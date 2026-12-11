IE498 项目数据集

来源：https://github.com/InPlusLab/ReentrancyStudy-Data
论文：Turn the Rudder: A Beacon of Reentrancy Detection for Smart Contracts on Ethereum（ICSE 2023）
固定版本：e3e089c4d119ac4de1398345c525f06dc4f2ef96

一、最先使用的文件

raw/ReentrancyStudy-Data/reentrancy_information.csv
主数据表，包含 address、true_positive，以及六个扫描工具的输出。
扫描工具：oyente、mythril、securify1、securify2、smartian、sailfish。
扫描输出中 1 表示告警，0 表示未告警，N/A 表示缺失分析结果。
保留原始字符串，不要把 N/A 自动替换成 0。

raw/ReentrancyStudy-Data/hash_to_address.json
作者提供的去重哈希与合约地址映射，用于进一步核查重复关系。

raw/ReentrancyStudy-Data/contract_information_etherscan.csv
作者收集的 Etherscan 合约元信息。

raw/ReentrancyStudy-Data/deduplicated_smart_contracts/
已从完整仓库中整理出主表内“至少一个工具告警”的 21,212 份候选合约对应源码。
该目录是本项目需要的子集，不是上游整个源码目录。
后续可以使用这些源码检查重复和相似合约，具体分组规则尚未实施。

raw/ReentrancyStudy-Data/reentrant_contracts/
上游提供的带标签重入合约目录，按原样保留。
该目录与 CSV 正标签是否一一对应，需要后续数据审计，不能预先假定。

raw/ReentrancyStudy-Data/paper/
上游论文文件。

raw/ReentrancyStudy-Data/materials_to_reentrancy.pdf
上游补充材料。

README.md、LICENSE、load_reentrancy_information.py
上游说明、许可证和读取示例，均按原样保留。没有执行上游脚本。

二、完整原始快照

downloads/ReentrancyStudy-Data-e3e089c4d119.tar.gz
这是固定版本的完整仓库压缩包。
其余未告警合约源码及 tools_output 原始工具输出仍在压缩包里，需要时再解压。
无需重新运行六个扫描器，即可使用主表开展原定的审查顺序模拟。

三、版本与校验记录

provenance/download_manifest.json：下载时间、固定版本、压缩包校验值和数据计数。
provenance/file_checksums.json：每个已提取文件的大小与 SHA-256 校验值。
provenance/github_commit.json：GitHub 提交元信息。
provenance/github_root_tree.json：上游根目录文件清单及 Git 对象校验值。

四、解释边界

主表包含 139,424 行，其中 21,212 份合约至少收到一个工具告警。
告警子集中 true_positive=1 的数量为 46，true_positive=0 的数量为 21,166。
标签历史已核查：初始 CSV 为 34 个正例（匹配仓库论文），2023-06-05 修订 7 个负标签为正，2024-10-28 再修订 5 个，成为当前 46 个；地址和扫描器输出未变。作者网站另版论文的 31 个正例与 34 版之间的关系仍待核查。详见 provenance/label_version_audit.json 和上一级 PAPER_READING_NOTES.md。
模拟审查中的成功应定义为发现作者提供的正标签，不代表本项目独立验证了可利用性。
当前已完成源码分组和一个固定历史/评估划分，见 processed/README.txt；尚未运行策略实验。下载时的原始计数与版本记录保持不变。

五、后续论文核查补充（2026-12-02）
候选源码中存在人工添加的 // <yes> Reentrancy 注释，不能用作预测特征，代码分组时也要防止标注干扰。地址对应检查已确认 CSV 46 正例与正例源码文件名集合一致，21,212 份候选源码覆盖完整。
