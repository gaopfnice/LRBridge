# LRBridge 复现说明

先打开 [主 Notebook](LRBridge.ipynb)。从根目录安装 requirements.txt 后即可按顺序运行默认模式。页面预先保存了矩阵规模、模型性能、候选配对、组织证据和图表。完整训练需要 CUDA、支持 bfloat16 的显卡、ESM3-open 权重访问权限及主说明中的 plm 依赖。

## 性能与预测

- 原始矩阵、序列和基因映射按 D1–D4 分开。每次重复使用同一组已冻结的外层划分与内层验证掩码。重复和折均从 0 编号。
- [原始逐折表](output/published/main_model/fold_metrics.tsv) 有 400 行。[逐次结果](output/published/main_model/repeat_metrics.tsv) 有 80 行。[汇总表](output/published/main_model/summary.tsv) 先平均五折，再计算 20 次均值及样本标准差。aupr 采用 average precision。
- [全部实验](output/published/benchmark_suite/summary_metrics.tsv) 保留历史名称 CRLM。主模型筛选条件为 random、full、esm3_open_1_4b。压缩 TSV 可用 pandas.read_table 读取。
- TRAIN 打开后，按输入顺序提取特征并写入 HDF5。正式预测使用 current_discovery.run_discovery。每个物理配对只平均未使用该配对作为负例的模型得分。输出的 candidates_all_oob_ranked.csv 包含排名、两条分支得分和有效袋数。默认模式展示论文 D1 的 887 对合格候选。
- 重新绘制归档结果运行 python plot.py。完整训练后运行 python plot.py --source runs。论文中的架构图作为导读图随仓库提供。

## 案例分析

运行 python case_study.py，四组分析按顺序写入 output/case_study。

| 分析 | 输入及实际计算 |
|---|---|
| 资源与通讯 | 核对六库成员关系，按合格构建体汇总 Shilts 检测，按患者比较 Jaccard、通讯排序、增量和六种评分稳定性 |
| 组织特征 | 汇总 CAF 到肿瘤细胞的胶原及其他基质贡献，复算 SPP1–CD44 距离对比，按状态汇总文献轴 |
| 配对重塑 | 比较配对肿瘤和邻近组织，计算每个方向的一致性、通路份额变化，导出分子对选择表 |
| 外部与结构证据 | 根据患者配对效应复算重复方向、精确二项检验及 BH 校正。由近远距离分数复核空间支持，整理距离及匹配对照，计算五个结构模型的 4 Å 接触数 |

外部复现要求至少六名可评价患者、方向一致比例至少 70% 且中位效应同向。空间支持要求三张切片中至少两张近距离分数高于远距离。两者共同支持 7 个通讯方向，涉及 6 对分子。RSPO3–ZNRF3 单独作为结构案例。匹配对照、方法原始通讯输出和参考库成员信息使用已计算的研究表。原始计数矩阵、完整外部算法环境、模型权重和训练检查点需另行准备。
