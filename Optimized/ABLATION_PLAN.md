# Zhuojun 的 OPDS 强化学习消融实验方案

**2026 年 11 月 26 日进度。** 种子 42 的八组验证已完成，B+F 第 20 轮在主指标上领先。八种组合的成绩、三项去除模块的比较和下一阶段的 VS Code 命令见[种子 42 消融汇总](results/factorial_seed42.md)。

**实验计划 · 2026-11-24**。基线取自小组提交 `73206d8`。研究问题是，给定股票、卖出数量和执行时段，PPO 能否通过调整拆单节奏，提高扣费后成交表现？

**最终报告择优选三个方案。** 第一轮 A–D 已按同一批 576 笔验证订单的逐单等权扣费后价格优势选出 B、D、A。新增的 E 和 F 分别从 Vanilla 出发，采用相同的选轮和入选规则。核对订单完成率，并在表现接近时比较跨月稳定性与目标金额加权结果。Vanilla 和 TWAP 单独列为对照。[第一轮结果](results/ablation_seed42_summary.md)

| 实验组 | 相对基线改变的一项 | 最直接的检验 |
| --- | --- | --- |
| 基线 | 原五档动作、原奖励、当日 GRU | 在统一验证流程中复现原策略 |
| A · 相对拆单动作 | 五档动作以剩余时段的均匀进度为参照 | 每段委托量、最后一段剩余量、净价格优势 |
| B · 扣费奖励 | 训练奖励扣除按成交子单估算的费用 | 小订单手续费、毛价格优势、完成率 |
| C · 前一日行情 | 用前一交易日行情初始化当天的 GRU | 开盘动作概率、真实与错配历史的验证差异 |
| D · 股票 × 时段 | 为 PPO 增加当前及剩余半小时段的历史价格优势 | 验证集净 PA、相对 Vanilla 与逐股固定时段策略的增量 |
| E · 等效委托动作去重 | 在 PPO 的动作输出层每种不同委托量保留一档 | 裁剪后重复的档位、成交时机与等权净 PA |
| F · 日内因果注意力 | 让订单进度查询当日已结束的 K 线 | 已见 K 线对动作的影响、未见 K 线遮蔽与等权净 PA |

## A · 让策略能选到均匀拆单

原动作按母单总量取 0%、25%、50%、75%、100%。10,000 股分 8 段时，均匀进度是首段卖出 1,250 股，原策略最小的非零选择是 2,500 股。把均匀进度放进动作空间后，PPO 可以学习何时加速或等待。代价是细拆可能多付最低手续费，所以判定收益时要同时看价格和费用。[原动作实现](provenance/qlib_source/rl/order_execution/interpreter.py)

**拟写代码**。在 `code/ablation_components.py` 增加 `RelativeScheduleActionInterpreter`，实现 Qlib 的 `ActionInterpreter` 接口，声明 `Discrete(5)`。本实验的固定交易窗口共有 8 个决策时段，用训练和回测共同传入的 `max_step=8` 与从零开始的 `state.cur_step` 计算剩余段数。下列是 `interpret(state, action)` 的核心逻辑。

```python
remaining = state.position
steps_left = self.max_step - state.cur_step
if steps_left <= 1:
    return remaining
unit = remaining / steps_left
choices = (0.0, 0.5 * unit, unit, 2.0 * unit, remaining)
return min(remaining, choices[action])
```

**验收**。首段五档应分别提交 0、625、1,250、2,500、10,000 股。若到倒数第二段还剩 3,000 股，均匀档应提交 1,500 股；最后一段的五个动作都应提交全部余量。分别在训练模拟器和正式回测记录第一段与最后一段的委托量，并另记实际成交量，以区分动作选择和整手取整。五档数量与基线相同，但含义已改变，本组从头训练。

## B · 让训练奖励计入拆单费用

原奖励由价格优势（PA）和成交量集中度惩罚组成。历史第 12 轮模型对 TWAP 的订单等权净优势为 11.09 bp，其中 10.38 bp 来自费用差异。该模型自身因最低费用额外付出的均值约 0.30 bp，值得检验的是不同订单规模下价格与费用的取舍。1 bp 等于 0.01%。[费用拆解](results/training_analysis.json) · [原奖励](provenance/qlib_source/rl/order_execution/reward.py)

训练入口通过 `--screen fee-adjusted` 加载 [FeeAdjustedPAPenaltyReward](code/ablation_components.py)。该类继承 `PAPenaltyReward`，父类已经乘过 `scale`。从 `state.history_exec` 取本决策段新增的底层成交，按每次 5 分钟成交的金额计算费用。买卖费率和最低费用从正式回测生效配置读取，并写入本次训练配置。本数据全为卖单，卖出费率为 0.0015，最低 5 元。

```text
子单费用 = 0（成交量为零），否则取 max(5 元, 费率 × 绝对成交金额)
本步费用 bp = 10,000 × 本步子单费用之和 / (母单目标量 × 订单时段基准均价)
本步奖励 = 父类返回值 − scale × 本步费用 bp
```

用成交记录的 `trade_value` 计算成交金额。分母中的时段均价与原 PA 使用同一订单窗口，仅用于事后评分。正式评估仍用实际成交量计算净 PA，并报告完成率。训练端以母单归一化，各步费用可相加。若母单未足额成交，两者分母有差异，应在对账中列出。[训练模拟器](provenance/qlib_source/rl/order_execution/simulator_simple.py) · [回测评分](code/evaluate.py)

**验收**。同样卖出 10,000 元，单次成交费用应为 15 元，十次各成交 1,000 元应共付 50 元。先用同一组底层成交数量和价格核对奖励估算与回测费用，再用同一组上层动作回放，单独量出整手和实际成交造成的偏差。将费用项置零时，应逐步还原原奖励。按训练期确定的金额分组边界，分别报告验证订单的价格、费用和完成率，以识别依靠少成交得到的表面改善。

## C · 让开盘动作利用真正的前一交易日

原网络的前向计算读取当日行情、剩余量占比与方向。首段决策时当日行情被遮蔽，进度相同，订单又全为卖单，因而所有订单得到相同的初始动作概率。前一日的量价形态如果有价值，最先应当在这里表现出来。[状态构造](provenance/qlib_source/rl/order_execution/interpreter.py) · [网络前向计算](provenance/qlib_source/rl/order_execution/network.py)

**已核对的数据问题**。9 只训练股票的归档特征文件中，`$close_1` 的表达式均使用 `Ref(..., 240)`。2020–2021 年归档交易日历有 486 个交易日，每日 48 根 5 分钟 K 线，240 根对应五个完整交易日。直接把现有 `data_processed_prev` 接进网络，会把五日前的行情当作前一日。[预处理配置](configs/pickle_data.yml) · [特征归档](data/pickle/feature/) · [交易日历](data/bin/calendars/5min.txt)

代码在 [previous_session.py](code/previous_session.py)。训练入口以 `--screen previous-session` 启用以下两处改动。

1. 在本地模块增加 `PreviousSessionDataProvider`。保留当前交易日的特征，按交易所日历定位同股票的前一交易日，取该日按时间排序的 48 行已处理当日量价特征，填入历史输入。价格与成交量的顺序沿用原网络。日期跨周末、节假日或数据集边界时，只取决策前已经存在的记录。缺失历史时显式标记并用零隐藏状态启动，同时统计覆盖率。
2. 增加 `PreviousSessionRecurrent`，复用原 `raw_fc` 和 `raw_rnn` 两次。先执行 `_, h_prev = raw_rnn(raw_fc(previous_session))`，再执行 `today_out, _ = raw_rnn(raw_fc(padded_today), h_prev)`。沿用原代码的前置零、`cur_tick` 索引、订单进度和方向分支。数据读取器的历史有效标记须经状态解释器传给网络，用于对缺失样本将 `h_prev` 清零。这样两组共享相同网络容量。

**验收**。抽查普通交易日、周一、节后首日和缺失历史，逐行比对股票与源时间戳。保持权重和可见行情相同，扰动尚未发生的当日 K 线，当前动作概率应保持一致；把历史隐藏状态清零，应还原基线输出。验证时再把真实前一日替换为同股票更早的交易日，比较开盘五档概率和全日净 PA。概率有变化只说明网络使用了历史，扣费后结果是否改善需要另行检验。

## D · 股票 × 时段

D 保留 Vanilla 的五档动作、奖励和 PPO 训练预算。在每个决策点额外提供两个数，分别是该股票当前半小时时段的历史平均毛价格优势，以及从当前起到收盘的最优时段比当前时段高出的优势，单位均为 bp。PPO 自行决定是否立即成交以及成交量。在最后一段，第二个特征等于零。

统计取自训练订单对应日期的 5 分钟成交价格。按本项目 09:30 至 14:54 的卖单窗口，将 47 根有效 K 线划为八段，其中最后一段有五根。每个交易日先计算该段均价相对全窗口均价的毛 PA，再对同一股票已完成的训练日等权平均。训练日只使用严格早于当天的记录；未知股票和没有历史的日期使用双零。验证读取本次训练目录中的同一份 `time_slot_prior.npz`。[时段统计](code/time_slot_prior.py) · [状态和网络](code/time_slot_policy.py)

两个特征按每 10 bp 缩放，经零初始化的线性层加入 GRU 的当日市场表示。默认隐藏维度为 64，共增加 128 个可训练参数；在相同种子下，两组从相同的初始动作概率开始学习。

先前的逐股固定时段规则按训练期扣费表现选定时段，在 576 笔验证订单上等权超过 Vanilla 约 0.96 bp，金额加权落后 7.48 bp。D 学的是连续时段特征如何与盘中行情配合。评估时在同一批订单上分别与 Vanilla 和该规则配对比较，列出等权、金额加权、月度结果及完成率。

## 如何接入现有项目

| 文件或入口 | 拟议修改 |
| --- | --- |
| [训练入口](code/train.py) | 继续调用已安装的 Qlib。以现有 YAML 为基础按实验组替换组件，保存完整生效配置、种子和权重到每次实验的独立目录。筛选阶段关闭训练结束后自动测试的 `run_backtest`。 |
| [训练配置](configs/train_opds.yml) 与 [回测配置](configs/backtest_opds.yml) | 用同一份实验定义生成两端配置。A 同时替换训练的 `action_interpreter` 和回测的 `strategies.1day.kwargs.action_interpreter`；B 只替换训练的 `reward`；C 两端同步替换数据提供器、状态解释器和网络。通过 `module_path` 加载项目自己的类，让训练和回测进程均能导入。 |
| [评估入口](code/evaluate.py) | 复用订单匹配、费用计算和 TWAP 汇总。增加按运行目录、权重、订单文件和分组评估的入口。现有归档流程固定了第 12、212 轮及 540 笔测试订单，新增流程应从本组配置和订单文件读取，并把结果写回该运行目录。 |

## 比较规则和实施顺序

1. **先打通验证回测。** 使用已有权重在 [576 笔验证订单](data/orders/valid_orders.pkl) 上跑正式交易所回测，核对逐单身份、费用和完成率。同一组交易规则下，TWAP 结果可供各组复用。记录主指标为同一批订单的平均净 PA 差，即逐笔计算“模型净 PA − TWAP 净 PA”再平均；同时报告金额加权结果、毛 PA、费用、零成交笔数及完成率。零成交单独列出并保留在完成率统计中；有零成交的组不以仅成交订单的均值判优。
2. **先写 A，再写 B 和 C。** A 改动最小，适合验证同一套动作能否贯穿训练与回测。B 的关键是费用对账，C 的关键是跨日数据对齐。每组先做上述小样本验收，再投入训练。
3. **每个候选方案先训练 32 轮。** 使用相同订单、种子 42、学习率、采样量、更新次数。每 4 轮留一个候选权重，统一按正式验证回测的主指标选最佳，并列时选较早轮次。基线可对原第 4 至 32 轮的八个归档权重重做验证。[原训练分析](ANALYSIS.md) · [归档权重](models/checkpoints/)
4. **确认可重复性。** 将候选组和基线用至少三个配对种子复验；按交易日配对汇总并报告波动。若 A 和 B 都有价值，再加 A+B 检验细拆与最低费用的交互。已分析过的 540 笔测试订单只作历史对照，最终样本外评价使用另留的后续时间窗口。

## 逐轮数据与绘图

[逐轮训练指标](results/ablation_epoch_metrics.csv) 每行对应一个 `scheme`、`seed`、`epoch`。用 `epoch` 作横轴，`train/pa` 是训练毛 PA，`val/pa` 是训练内验证毛 PA。每四轮验证一次，其余轮次的验证列留空。B 的奖励额外扣除估算费用，比较不同方案的执行表现时统一使用正式回测的净 PA。Vanilla 归档有 212 轮，与 A–D 的训练曲线对照时取前 32 轮。

原始文件保存在本地运行目录的 `outputs/train_result.csv`、`outputs/validation_result.csv` 和 `outputs/checkpoints/`。训练期间或结束后，从 `Optimized` 运行以下命令即可刷新汇总表。

```powershell
.\.venv\Scripts\python.exe code\export_epoch_metrics.py
```

[候选权重的正式扣费指标](results/ablation_checkpoint_metrics.csv) 记录四个方案每四轮一个候选的交易所回测结果。用它绘制扣费后曲线，按同一批验证订单对照 Vanilla。[种子 42 筛选结果](results/ablation_seed42_summary.md)

## 首轮运行方式

已选定逐订单等权的扣费后优势作为主指标。首轮使用种子 42 的归档基线和从头训练的 A。两组在本机执行同一验证回测。历史基线训练使用 RTX 5060 Laptop；本机的 GPU 和 Python 补丁版本与原环境有差异，复验时可用同机重训的基线衡量这部分变动。

从 `Optimized/` 打开 PowerShell。以下命令依次比较八个基线检查点、训练 A、再按相同规则选择 A 的检查点。每次验证使用独立输出目录。

```powershell
.\run.ps1 -Stage validate -ScriptArguments @('--output', 'runs/baseline_valid')
.\run.ps1 -Stage train -ScriptArguments @('--screen', 'relative-schedule', '--run-dir', 'runs/relative_schedule_42')
.\run.ps1 -Stage validate -ScriptArguments @('--run-dir', 'runs/relative_schedule_42', '--output', 'runs/relative_valid')
```

自定义权重用 `--weights`，订单用 `--orders`。A 须同时给出训练时的 `--run-dir` 以加载正确的动作定义。验证产物包括逐笔 `paired_orders.csv`、候选权重的 `comparison.csv` 和最佳权重的 `selection.json`。需要逐步分析时，加 `--record-steps` 保存每个候选模型的动作、委托量与成交量。训练进度记录在运行目录的 `status.json`。

### 方案 B

在 `Optimized/` 的 PowerShell 终端启动独立的 32 轮训练。训练和验证使用原五档动作以及种子 42。

```powershell
.\.venv\Scripts\python.exe -u -W "ignore:The behavior of:FutureWarning:qlib.rl.order_execution.simulator_simple" code\train.py --screen fee-adjusted --run-dir runs\fee_adjusted_42
```

首轮完成后可以在第二个终端观察曲线，也可以一开始就启动绘图程序等候首轮记录。训练状态文件须已创建。

```powershell
.\.venv\Scripts\python.exe code\plot_run.py runs\fee_adjusted_42 --watch
```

`order_fee_bps` 和 `val/order_fee_bps` 记录每笔母单总模拟费用的均值。训练结束后运行正式验证回测，按实际成交金额计费，并与同订单 TWAP 配对。

```powershell
.\run.ps1 -Stage validate -ScriptArguments @('--run-dir', 'runs/fee_adjusted_42', '--output', 'runs/fee_adjusted_valid')
```

B 的每个验证检查点另有 `by_size.csv`，按训练订单目标金额的三分位点分组，记录两种策略的毛 PA、费用、完成率和扣费后差值。给 Vanilla 或 A 的验证命令加 `--by-size` 可生成相同口径的表。跨方案比较时使用同一批验证订单的净 PA；B 的训练奖励额外扣费，因此其绝对数值与 A 的训练奖励含义不同。

**小样本对账结果**。CPU 上完成了一轮缩小规模的 PPO 更新。用该权重回测 2021-07-01 的三笔验证订单，覆盖小、中、大三个金额组。把正式回测的 36 笔非零成交交给 B 的计费函数，逐笔费用与交易所记录完全一致。在训练模拟器中回放相同的上层动作，每笔母单的总费用与正式回测最多相差 0.83 元（四舍五入），反映两套模拟器的实际成交差异。该检查验证了计费实现，模型表现仍需以完整验证集衡量。

### 方案 C

从 `Optimized/` 的 PowerShell 终端启动种子 42 的 32 轮独立实验。运行目录保存生效配置、每轮权重和进度。启动时 `status.json` 的 `history_coverage` 会记录训练和验证订单各有多少笔能取得前一交易日的完整行情。

```powershell
.\.venv\Scripts\python.exe -u -W "ignore:The behavior of:FutureWarning:qlib.rl.order_execution.simulator_simple" code\train.py --screen previous-session --run-dir runs\previous_session_42
```

待运行目录中出现 `status.json`，在同目录的第二个终端查看每轮曲线。

```powershell
.\.venv\Scripts\python.exe code\plot_run.py runs\previous_session_42 --watch
```

训练完成后，先用真实前一交易日对八个候选权重做扣费验证。对入选的同一权重，可另用 `--history-lag 2` 替换为同股票前两个交易日的行情，检查净 PA 对历史配对是否敏感。两次验证分别使用独立输出目录。给两次命令加 `--record-steps`，每个权重将额外导出 `opening_probabilities.csv`，其中五列依次对应委托母单目标量的 0%、25%、50%、75%、100%。

```powershell
.\.venv\Scripts\python.exe code\validate.py --run-dir runs\previous_session_42 --output runs\previous_session_valid
```

### 方案 D

等方案 C 完成后，在 VS Code 的 PowerShell 中运行下面两行。训练会在 E 盘创建独立目录，保存时段统计快照、生效配置、训练进度和每轮权重。

```powershell
Set-Location -LiteralPath 'E:\HKU\Sem1\ARIN7101\Final\qlib-RL-trading\Optimized'
.\.venv\Scripts\python.exe -u -W "ignore:The behavior of:FutureWarning:qlib.rl.order_execution.simulator_simple" code\train.py --screen stock-time-slot --run-dir runs\stock_time_slot_42
```

看到 `Train iteration 1/32` 后，在同一目录的第二个终端运行绘图命令。第一轮结束后会生成曲线。训练完成后，再运行验证命令，以逐笔扣费后表现比较第 4、8、…、32 轮。

```powershell
.\.venv\Scripts\python.exe code\plot_run.py runs\stock_time_slot_42 --watch
```

```powershell
.\.venv\Scripts\python.exe code\validate.py --run-dir runs\stock_time_slot_42 --by-size --output runs\stock_time_slot_valid
```

### 结构实验 E 和 F · 2026-11-25

**E 优先检验 PPO 的动作输出层。** Vanilla 对五个母单比例打分，再将委托量截到剩余量。例如只剩 20% 时，五个标签对应的实际委托比例是 0%、20%、20%、20%、20%。E 在 Softmax 前遮住重复档位，相同余量只用一档表示。最后一个决策段只保留提交全部余量的一档。这样采样、PPO 的动作概率和熵、回测选档都对应不同的委托选择。该改动不增加可训练参数，主要检验减少重复探索能否改善成交时机。整手取整及实际成交仍由原回测处理。[动作头实现](code/unique_action_policy.py)

用 Vanilla 第 12 轮回放 576 笔验证订单，逐单净 PA 复现归档结果。只统计非末段且仍有至少 1% 母单量待执行的决策，3,164 次中有 696 次出现重复档位（22.0%），分布在 558 笔订单中。这是 E 能改变决策分布的场景占比，收益须由正式训练后的扣费回测衡量。[回放计数](runs/vanilla_action_probe_20261125_002130/summary.json)

**F 检验市场信息与订单进度的融合方式。** Vanilla 取行情 GRU 在最近一根已结束 K 线的隐藏状态，再与订单进度 GRU 的输出拼接。F 用当前订单进度作为查询，对当天已结束的 5 分钟 K 线隐藏状态做单头注意力，将加权结果通过门控并入原市场摘要。默认增加两个 64→8 的无偏置投影和一个标量，共 1,025 个参数。门控从零开始，同种子下与 Vanilla 有相同的初始动作概率和价值估计。开盘沿用原摘要，盘中显式遮住当前及未来 K 线。[网络实现](code/intraday_attention.py)

在 VS Code PowerShell 中先定位到 Optimized，然后一次启动一个实验。两个命令各从 Vanilla 独立训练 32 轮，默认使用种子 42。

```powershell
Set-Location -LiteralPath 'E:\HKU\Sem1\ARIN7101\Final\qlib-RL-trading\Optimized'
.\.venv\Scripts\python.exe -u -W "ignore:The behavior of:FutureWarning:qlib.rl.order_execution.simulator_simple" code\train.py --screen unique-actions --run-dir runs\unique_actions_42
```

E 结束后运行 F。

```powershell
.\.venv\Scripts\python.exe -u -W "ignore:The behavior of:FutureWarning:qlib.rl.order_execution.simulator_simple" code\train.py --screen intraday-attention --run-dir runs\intraday_attention_42
```

在第二个终端执行 `code\plot_run.py` 可以跟踪每轮训练曲线。训练结束后分别对第 4、8、…、32 轮做正式扣费验证，再刷新逐轮日志汇总。

```powershell
.\.venv\Scripts\python.exe code\plot_run.py runs\unique_actions_42 --watch
.\.venv\Scripts\python.exe code\validate.py --run-dir runs\unique_actions_42 --by-size --output runs\unique_actions_valid_42
.\.venv\Scripts\python.exe code\validate.py --run-dir runs\intraday_attention_42 --by-size --output runs\intraday_attention_valid_42
.\.venv\Scripts\python.exe code\export_epoch_metrics.py
```

F 的进度图使用 `runs\intraday_attention_42`。主要比较同一组订单的等权净 PA 相对 Vanilla 第 12 轮的差，同时列出完成率、月度表现及目标金额加权结果。种子 42 与这个已用于筛选的验证窗口可用于初筛，稳定性另用新种子和预留时间窗口复验。

## B、D、F 的组合消融

六个单项和 Vanilla 的候选权重使用同一验证口径筛选。B、D、F 入选下一轮。[单项结果及逐轮数据](results/single_scheme_seed42.md)

B 在 PPO 训练奖励里扣费，D 提供按股票和时段统计的历史特征，F 让订单进度决定怎样加权已结束的日内 K 线。D 和 F 共用行情 GRU。组合网络先计算 F 的行情摘要，再加上 D 的时段特征。和两个单项一样，新增分支从零贡献开始训练。含 D 的运行会单独保存训练集时段统计快照。

| 新训练 | 包含的改动 | 与完整模型配对时回答的问题 |
|---|---|---|
| B+D+F | 奖励、时段特征、注意力 | 三项一起相对 Vanilla 的总效果 |
| D+F | 时段特征、注意力 | B 在 D 和 F 已启用时贡献多少 |
| B+F | 奖励、注意力 | D 在 B 和 F 已启用时贡献多少 |
| B+D | 奖励、时段特征 | F 在 B 和 D 已启用时贡献多少 |

四组各自从种子 42 初始化，独立训练 32 轮。加上已有的 Vanilla、B、D、F，正好覆盖三项开关的八种组合。统一按 576 笔验证卖单等权净 PA 在第 4、8、…、32 轮中择优，同分选较早轮。每项的条件贡献等于完整模型与对应双项模型在同一批订单上的配对平均差。现有 Vanilla 来自小组归档，训练机器与本机不同。

在 VS Code 的 PowerShell 先启动完整模型。命令适用于从仓库根目录或其他目录打开的终端。

```powershell
Set-Location -LiteralPath 'E:\HKU\Sem1\ARIN7101\Final\qlib-RL-trading\Optimized'
.\.venv\Scripts\python.exe -u -W "ignore:The behavior of:FutureWarning:qlib.rl.order_execution.simulator_simple" code\train.py --screen bdf --run-dir runs\combo_bdf_42
```

在第二个终端进入同一个 Optimized 目录后，可运行 `.\.venv\Scripts\python.exe code\plot_run.py runs\combo_bdf_42 --watch` 查看曲线。等完整模型训练结束，同一训练终端可依次运行三个双项模型，每组有独立目录。

```powershell
foreach ($pair in 'df', 'bf', 'bd') {
    .\.venv\Scripts\python.exe -u -W "ignore:The behavior of:FutureWarning:qlib.rl.order_execution.simulator_simple" code\train.py --screen $pair --run-dir "runs\combo_${pair}_42"
    if ($LASTEXITCODE -ne 0) { break }
}
```

训练后可以用以下命令验证完整模型。把两处 `bdf` 换成 `df`、`bf`、`bd` 即可验证对应的双项模型。每个输出目录首次运行时创建。训练进度及每轮画图数据可用 `code\export_epoch_metrics.py` 汇总。

```powershell
.\.venv\Scripts\python.exe code\validate.py --run-dir runs\combo_bdf_42 --by-size --output runs\combo_bdf_42\validation_net_ranking
```
