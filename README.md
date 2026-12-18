# 中国版宏观接管模型（China Two-Channel Macro Takeover）

P2 的完整可运行复现包。以 *Anatomy of a Smooth Transition* 为基石，
构建中国版宏观接管模型：国企就业蓄水池（ES）＋以工代赈（EW），财政门受显性
负债率、隐性软信贷、土地收入三条约束。本模型是确定性总量切换系统，参数为
显式设定，尚未估计。

## 研究问题

AGI 过度替代劳动、市场就业单调趋零的情景下，中国的双通道公共就业能否把经济
留在平滑盆地，让残余失业归零、消费守住地板；债务上限、土地财政收缩、软信贷
约束如何移动财政门的临界自动化速度。

## 文件清单

| 文件 | 用途 |
|---|---|
| `china_macro_model.py` | 核心模型；加载归档引擎，内置 parity、财政闭合与债务上限诊断 |
| `engine/` | 自包含权威引擎副本：`double_task_sim_unified.py`、`double_task_sim_v4.py` |
| `rerun_all.py` | 跨平台一键复跑 24 个脚本：模型基准、D1/D2/D3、E1/E2、AI 租金税、CE 重构分析、实证面板与配图，并同步论文图 |
| `audit_p2.py` | 独立数值、会计闭合、债务上限和确定性复跑审计 |
| `audit_minor6.py` | 六项口径修复的针对性验收：表3字段、experience路径与正文声明 |
| `audit_submission.py` | 投稿级源文—表格—图形—引用交叉审计，当前 116 项 |
| `run_experiments.py` | 四制度门槛、gA 网格、单因素扫描 |
| `run_state_experiments.py` | 国企生产化、效率代价、临界 sCap 与折价扫描 |
| `run_chi_endog_experiments.py` | 内生折价、U 型路径、softRatio 与学习/僵尸化力量 |
| `run_validation.py` | 外部锚定、现实检验与联合极端情景 |
| `run_deepening_simulations.py` | D1/D2 深化、二维相图、蒙特卡洛和财政受限扫描 |
| `d2_zombie_critical.py` | D2 僵尸临界、工资锚定与覆盖率诊断 |
| `run_d3_simulations.py` | D3 挤出、污名、净就业路径与蒙特卡洛 |
| `run_fiscal_taxbase_experiments.py` | E1 可征税资本/AGI 收益捕获侵蚀与替代融资 |
| `run_externality_experiments.py` | E2 有符号、分国企/工赈通道的公共就业外部效应 |
| `run_ai_levy_experiment.py` | AI 租金税门槛表（CE Table 3）与敏感性实验 |
| `ce_replication/` | CE 重构分析：E1/E2 临界速度与可行性网格、E3--E5 门敏感性、财政角点扫描与图 6 |
| `make_figures.py` | 正文图 1–4 与专题图，输出 PDF/PNG |
| `make_deepening_figures.py` | D1/D2 深化配图 |
| `make_d3_figures.py` | D3 机制与蒙特卡洛配图 |
| `make_p2_combined_figure.py` | 正文四面板组合图 |
| `make_repro_manifest.py` | 生成代码与输出文件的 SHA-256 清单 |
| `design_note.md`、`data_anchors.md` | 结构设计、方程、参数和数据锚定说明 |
| `outputs/` | 全部 CSV、JSON、TXT、PDF、PNG 结果与图形；本地复跑日志不入库 |
| `requirements.txt` | 标准科学 Python 依赖：numpy、matplotlib、pandas、statsmodels |
| `empirical_replication/` | CE 投稿的跨国实证范围检验：原始公开数据、构建面板与回归脚本、结果表 |
| `ce_replication/README.md` | CE 重构分析的复现说明与输出清单 |

## 环境与复跑

P2 当前正文采用**固定 30% 折价基准**；D1/D2/D3 扩展显式开启
`chi_endog=True, chi_model='experience'`。跨平台一键复跑：

```
python -m pip install -r requirements.txt
python rerun_all.py
```

该驱动使用当前 Python 解释器，依次运行模型基准、外部锚定、D1/D2/D3、E1/E2、
AI 租金税、CE 重构分析（`ce_replication/`）、跨国实证复现（`empirical_replication/`）
和全部配图，并把论文使用的旧版图片同步到 `../p2_paper/figures/`（若该目录存在）。
需要 numpy、matplotlib、pandas 与 statsmodels；不需要联网下载数据。CE 投稿使用的
`outputs/fig6_corner_relevance.*` 亦由重构脚本重新生成。复跑结果写入 `outputs/`、
`ce_replication/results/` 与 `empirical_replication/results/`。

## 实证范围检验复现包（`empirical_replication/`）

CE 投稿第 7 节“Empirical Scope Check”的完整复现材料。原始数据（ILO、World Bank、
IMF）已随包归档在 `empirical_replication/raw/`，不需要联网下载。依次运行：

```
cd empirical_replication
python build_panel.py       # 生成 panel.csv
python run_analysis.py      # 基准衰退面板与 COVID 事件回归
python run_analysis2.py     # 非高收入样本、二次项、尾部检验
python run_upgraded.py      # 公共企业就业份额与债务头寸的升级设计
python labor_hoarding.py    # 劳动囤积机制检验
```

输出写入 `empirical_replication/results/`。除 numpy、matplotlib 外还需要 `pandas` 与
`statsmodels`（见 `requirements.txt`）。

### 表3与 D1 的归档口径

- `outputs/state_gA_tradeoff.csv` 同时保留不同量纲的字段：`Y_S` 是末期国企产出
  **水平值**，`state_share` 是末期国企产出份额；`H_debt_end` 是末期隐性债务
  **存量**，`soft_debt_gdp` 是隐性债务/GDP 的路径最大值。`hCap` 约束后者，
  不能用存量列判断是否突破上限。
- `outputs/chi_endog_path.csv` 和 `outputs/chi_endog_compare.csv` 保留早期
  `chi_model='simple'` 口径，不用于正文 D1 的 experience 图。
- `outputs/chi_endog_path_experience.csv` 由 `make_deepening_figures.py` 自动生成，
  明确标注 `chi_model='experience'`，完整保存 `gA=.05/.10/.14` 的逐期路径；
  它是 `figd1_chi_path` 与正文组合图 `fig5_endogenous_mechanisms` 面板 (a)
  的可追溯数据源。正文门参数与代码字段的对应为 `c0=q=.30`、
  `early_window=10`、`early_labor_floor=.50`、`stress_thresh=.50`、
  `soc_period=10`；社会压力阈值作用于 `alpha_s*Urem/LS`，不是直接作用于失业率。
- `outputs/param_sweep.csv` 与 `fig3_sensitivity` 的纵轴是最低消费，不代表门判据结果：
  `sCap=0→0.45` 对应 `minC=0.3857→0.5137`；`dCap=0.50` 因初始显性债务
  `B_gov0=0.685` 已超过上限而触发债务门，尽管 `minC=0.4023` 仍高于消费地板。
  因此图题不再使用 “all smooth”，生存结论仅限可行参数范围。

独立审计与确定性复跑：

```
python audit_p2.py --repeat
python audit_minor6.py
python audit_submission.py --paper /path/to/p2_paper
```

第二条命令另外验收表3存量/水平字段、experience 全路径与引擎逐值一致性，
以及正文六项口径声明，结果写入 `outputs/minor6_audit.json`。独立代码包没有相邻
论文目录时自动跳过正文检查；也可用 `python audit_minor6.py --paper /path/to/manuscript.tex`
显式指定正文。

`audit_p2.py` 复核正文门槛、边界路径、外部检验、D1/D2/D3 与 E1/E2 数字、人口与财政闭合、
债务上限、税捕获公式、通道拆分及净就业恒等式，然后重复 D1/D2/D3/E1/E2 并比较所有数值输出文件的 SHA-256。
结果写入 `outputs/p2_audit_checks.json`。

以下为历史分步复跑说明。需要 Python 3.11+ 及 numpy、matplotlib。
在 Windows 上如 `python` 未指向预期环境，可使用 Python 解释器的完整路径。
按顺序运行：

```
python china_macro_model.py    # 四制度对照 + parity 校验 + 会计闭合
python run_experiments.py      # 分岔门槛与参数扫描，落盘到 outputs/
python run_state_experiments.py # 方向 A：国企生产化效率与临界 sCap
python run_chi_endog_experiments.py # chi_S 内生化：U 型折价与 softRatio 政策分岔
python run_ration_phase2_experiments.py # 第二阶段：配给覆盖、临界可征用比例与资源负担
python run_validation.py       # 数据锚定外部检验与极端情景，落盘 validation_*
python make_figures.py         # 配图到 outputs/
```

模型通过 importlib 加载随项目 `engine/` 目录的引擎副本，不修改引擎的非财政逻辑。
项目自包含，不依赖外部 20261110 目录，整个文件夹可整体复制到任意位置复跑；
已验证运行时 unified 与 v4 均从本地 engine 目录加载。

## 关键结果

> **口径说明（CE 投稿版）**：跨财政设定的数字不能直接比较。零借款、无土地收入角点的同设定结果为 workfare `0.0965`、硬预算生产型 reservoir `0.1408`（约高 46%）；中国基线同设定为 workfare `0.1402`、生产型 `0.1440`（约高 2.7%）。下表保留早期全锚定/软信贷实验输出；其中 `0.1442` 不应与零借款角点的 `0.0965` 直接相除后表述为同一财政设定下的优势。

临界自动化速度 gA*（tau=.15，bisection，成功判据 minC>=0.30 且 smooth）：

| 制度 | gA* | 说明 |
|---|---|---|
| none | ≤0.005 | 搜索下界，无保护 |
| transfer | ≤0.005 | 搜索下界，纯转移不构成门槛保护 |
| workfare | 0.0965 | 基石单通道口径，与权威 check 0.0964 一致 |
| china | 0.1442 | 国企生产化（chi_S=.30），全参数数据锚定，门槛提高约 49% |

在 gA=0.10 时，单通道工赈已崩溃（minC 0.297），中国版固定折价生产型基准仍平滑
（minC 0.421、残余失业归零）。

方向 A（国企生产化）核心结论：国企从纯就业容器升级为有产出部门，人均产出
锚定为市场人均产出的 0.70（TFP 折价 30%），软信贷由真实亏损驱动。临界国企
容量政策曲线显示：gA≤.14 时 sCap=0 已平滑；gA=.142/.144 的最小总容量为
.0505/.1119，仍低于基线 .12，故基线容量到 .144 仍无需扩容；首个需扩容的网格点是
gA=.145（最小总容量 .1464，比基线高 .0264）；gA≥.148 后即使 sCap=.50 也无法守住。生产化整体把门槛从纯容器
.1402 提升到固定折价基准 .1442，国企自融资使基准末期显性债务率约为 .015。

chi_S 内生化（**simple 旧口径归档**）核心结论：折价从固定 .30 升级为学习曲线（向 .10
收敛）与软预算僵尸化（随软依赖恶化）两条对立动态。临界 gA 几乎不变（内生
.1445、固定 .1442），但折价呈 U 型：初期学习主导降到 .17–.18，市场消亡后软
依赖爆炸、末期回升到 .38–.50。这揭示"接管后的二次僵尸化"：即使 full
absorption 名义平滑，市场部门消亡后国企失去自融资能力、内生滑入僵尸盆地。
硬化软预算（softRatio→0）把折价锁在学习下限 .10、完全避免僵尸化，且国企不
退出、残余失业归零。

正文 D1/D2/D3 与对应图形使用 **experience 口径**，不与上述 simple 数值混用：
在 `gA=.05/.10/.14` 下，折价最低约 .15、末期约 .30，完整逐期结果见
`chi_endog_path_experience.csv`。两种口径的 U 型机制一致，数值水平分别归档。

第二阶段（配给通道化）核心结论：公共就业被重新定位为 AGI 剩余的发放通道而非
生产组织。AGI 总产出始终是实际配给的数倍，配给的真实资源负担（ration/GDP）
峰值约 19%、长期不到 1%，僵尸化在物质上近乎免费。真正的约束是政府的剩余调配
能力：bisection 给出临界可征用比例约 .19-.20（各 gA 下 .185-.203），政府只需
保持约 20% 的调配能力，配给就可行；低于此，配给断裂不是因为东西不够，而是调配
不到。当前配给全部经就业通道发放（work_share=1），是第三阶段去工作化的对照基准。

校验：parity 与引擎 full-absorption 逐数组 max|diff|=3.3e-16；财政闭合
max unfin=0；人口恒等式 LD+ES+EW+Urem=LS 逐期成立。

## 数据锚定与稳健性（M1 深化，详见 data_anchors.md）

参数改用公开权威统计锚定，模型正文基准即数据锚定：dCap 对负债率 73.1%（偏差 -0.1%）、
land0 对土地出让/GDP 3.6%（偏差 0）、B_gov0 对初始显性债务 68.5%、i_soft 对
城投融资约 4%、sCap 为国企就业扩张容量；hCap=.05 是公共就业专项新增软信贷政策上限，
不是全部 LGFV 或广义隐性债务存量估计。固定折价生产型国企的全锚定门槛为
0.1442；该值对应中国财政设定，不能与零借款角点的 workfare 0.0965 直接组成同设定优势百分比。wS/wW 是体面工资政策参数，现实低技能群体
工资参照见 data_anchors.md。

联合极端情景（参数同时取经验区间端点）：worst 0.1423、anchored 0.1442、
best 0.1476，门槛从 worst 到 best 变化约 3.7%。worst 情景 sCap binding，
但以工代赈承担主力、残余失业清零；高 gA 端触发的是路径门（自动化速度本身），
不是财政门或社会门。分岔优势不依赖乐观假设，基准边界是自动化推进速度。

E1 税基实验进一步区分“常规财政上限”和“可征税收益捕获”。最大捕获侵蚀 50% 且不补偿时，
临界速度从 0.144231 降至 0.070966，gA=.10 最低消费降至 0.268205；补偿一半后临界速度
恢复至 0.143940，但最低消费仅为 0.354197；全额补偿严格退回基准。这里的侵蚀和补偿
均为压力情景，不是经验估计。

E2 外部效应实验允许 rho_S、rho_W 分别取正（挤出）或负（挤入）。D3 口径下，对称
rho 从 -.30 到 +.30 时，临界速度从 0.148817 单调降至 0.141033。“国企挤出 .15、工赈
挤入 .15”的混合情景净就业比率为 1.114，说明永久国企岗位与临时工赈不能共用一个
无符号系数。所有 rho 均为约化情景，而非实证点估计。

## 条件命题与已知局限

1. 软预算是缓冲还是风险，取决于 softRatio、hCap 与摊销、利率的相对大小；
   软信贷含息、须摊销，不是免费午餐。
2. 土地收入为外生下降路径，landDecay 扫描，不主张单一预测值。
3. fixed 工资叠加 GDP 指数增长会在长期快速稀释债务，这是口径结果，不是长期
   债务可持续的预测。
4. 国企生产为线性、固定 TFP 折价，未建模国企资本积累与行业异质 TFP；系统无
   随机冲击、无主体异质性。参数已做数据锚定与外部检验，但仍非计量估计；带
   置信区间的完整 SMM/间接推断是项目 2 的工作。
5. 扩大国企容量时最低消费上升：`sCap=0→0.45` 对应 `minC=0.3857→0.5137`；
   这不等于门判据改变。可行范围内的财政参数主要改变消费水平与岗位配置；
   低于初始债务的 `dCap` 仍会因债务门直接判为不可行。
6. E1 的税捕获率与 E2 的外部效应均是约化情景；模型尚未刻画完整两阶段财政转型、
   公共持股/主权基金、AI 生产部门市场结构、货币反馈和人口异质性。

## 可核验锚点

- 政府债务 102.5 万亿、负债率约 73%：http://www.npc.gov.cn/npc/c2/c30834/202608/t20260831_457292.html
- 化债、软预算、土地财政：https://finance.sina.com.cn/wm/2026-07-04/doc-inifrana2273570.shtml
- 国企就业责任与自动化偏向：https://www.frontiersin.org/articles/10.3389/fpsyg.2022.874820/pdf
- 国企宏观稳定器：https://cem.cau.edu.cn/module/download/downfile.jsp?classid=0&filename=b2572f7407354b7c8442a9dddf671674.pdf
- 以工代赈：https://www.gov.cn/zhengce/202512/content_7050564.htm
- 就业友好型 AI 意见（节奏门、失业缓冲期）：https://www.gov.cn/gongbao/2026/issue_13086/202611/content_7085636.html
