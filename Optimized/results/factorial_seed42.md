# B、D、F 的 PPO 订单执行消融

**B+F 在种子 42 的八组消融中排名第一。在后续 2022 年第一季度，B+F 的三种子平均净价格优势比 Vanilla 高 0.92 bp，按交易日估计的 95% 区间为 [−5.76, +8.56] bp。** 三个种子中两次领先，一次落后。三种子平均差在原验证窗口为 −1.25 bp，现有数据尚不足以支持 B+F 稳定优于 Vanilla。报告考察扣费奖励 B、股票 × 时段特征 D、日内因果注意力 F。1 bp 等于 0.01%。

## 八种组合的验证结果

验证窗口是 2021 年 7–9 月，覆盖 9 只股票、64 个交易日。各组都从第 4、8、…、32 轮的 8 个候选权重中，按全部订单的等权净 PA 择优，同分取较早轮。Vanilla 使用小组归档训练的前 32 轮作对照，训练机器与本机不同。每一组的最佳权重平均成交完成率均为 99.73%，零成交订单数均为 0。

| 模型 | 最佳轮次 | 净 PA（bp） | 相对 Vanilla（bp） | 按目标金额加权的相对差（bp） |
|---|---:|---:|---:|---:|
| B+F | 20 | −6.79 | +2.40 | +22.69 |
| B+D+F | 20 | −8.58 | +0.60 | +11.94 |
| F | 8 | −8.79 | +0.39 | −1.44 |
| Vanilla | 12 | −9.19 | 0.00 | 0.00 |
| D+F | 4 | −9.67 | −0.49 | −22.32 |
| B | 12 | −10.52 | −1.34 | +8.25 |
| B+D | 20 | −10.98 | −1.79 | −15.27 |
| D | 20 | −11.24 | −2.05 | +2.83 |

## 去掉一个模块后的配对比较

表中差值为完整模型的等权净 PA 减去双项模型的等权净 PA，正值表示加入该模块后表现提高。

| 加入的模块 | 对照 | 等权净差（bp） | 金额加权净差（bp） | 等权净差的 95% 区间（bp） |
|---|---|---:|---:|---:|
| B · 扣费奖励 | B+D+F 减 D+F | +1.09 | +34.26 | [−12.70, +15.26] |
| D · 股票 × 时段 | B+D+F 减 B+F | −1.79 | −10.75 | [−7.34, +3.63] |
| F · 日内注意力 | B+D+F 减 B+D | +2.40 | +27.21 | [−5.24, +10.78] |

最后完成的 B+D 与 B+D+F 都在第 20 轮达到最佳净 PA。加入 F 后，毛 PA 从 +4.03 升至 +6.43 bp，手续费仅增加约 0.004 bp。相同轮次下，第 4 轮两组持平，此后的七个候选点全部由 B+D+F 领先。按订单规模，大单平均改善 11.65 bp，中单下降 5.58 bp，小单下降 0.24 bp。SH600010 占目标金额的 87.85%；去掉它后，F 的等权差值为 −0.83 bp，金额加权差值为 −0.66 bp。

固定已选权重，按交易日整组重抽样 20,000 次，B+F 相对 Vanilla 的等权差值 95% 区间为 [−2.67, +7.60] bp。表中三个去除模块的比较区间也都包含零。基于这轮筛选，实验选定 B+F 与 Vanilla 做配对复验。单个模块的条件贡献仅在种子 42 上测量。

[八组指标、候选轮次与权重哈希](factorial_seed42_models.csv) · [三项条件贡献及其区间](factorial_seed42_effects.csv) · [消融结果图](factorial_seed42.png) · [B+D 的八个候选与 F 对照](combo_bd_vs_bdf_seed42_checkpoints.csv) · [F 的逐轮比较图](combo_bd_vs_bdf_seed42.png) · [逐轮训练数据](ablation_epoch_metrics.csv)

## 三个随机种子的验证集复验

每个种子沿用相同的 32 轮训练预算和八选一规则。以下是同一批 576 笔验证订单上的等权扣费后价格优势。种子 43、44 的四组均在同一台机器复验。所有轮次在读取 2022 年第一季度的回测表现前确定。[冻结权重、哈希与评价规则](holdout_2022q1/protocol.json)

| 种子 | Vanilla 轮次 | B+F 轮次 | Vanilla 净 PA（bp） | B+F 净 PA（bp） | B+F 减 Vanilla（bp） |
|---:|---:|---:|---:|---:|---:|
| 42 | 12 | 20 | −9.19 | −6.79 | +2.40 |
| 43 | 12 | 32 | −7.55 | −11.14 | −3.58 |
| 44 | 24 | 12 | −8.59 | −11.16 | −2.57 |
| 三种子等权平均 | | | −8.44 | −9.69 | **−1.25** |

B+F 在种子 42 的验证集排名第一，在两个复验种子上均落后于 Vanilla。种子 43、44 的手续费分别少约 0.04、0.23 bp，扣费前成交价格优势分别低约 3.63、2.80 bp。

## 2022 年第一季度样本外评估

测试窗口为 2022 年 1 月 4 日至 3 月 31 日。固定原来的 9 只股票，每只股票每个交易日一笔模拟卖单，58 个交易日共 522 笔。六个权重与 TWAP 使用相同的逐笔目标量、5 分钟行情、09:30 至 14:54 执行窗口、100 股交易单位、卖出费率 0.15% 和最低 5 元费用。主指标沿用验证阶段定义，按订单等权平均成交价格优势减去实际成交费用折算的基点数，越高越好。

特征沿用原 Qlib 表达式和训练期归一化统计量，使用测试日前的行情计算滞后特征。在 2021 年 12 月 20–30 日的重叠样本，九只股票的新旧特征与回测行情逐值一致，订单目标量也复现了原生成结果。订单生成器沿用种子 1234，每只股票使用一个固定系数乘以当日前 47 个五分钟时点的平均成交量。订单规模因而用到了当日事后可知的成交量，结果描述这批模拟母单的执行表现。2021 年第四季度的 540 笔订单已用于历史分析，此处单独使用后续季度。[订单明细](../data/holdout_2022q1/orders.csv) · [数据校验清单](../data/holdout_2022q1/manifest.json)

### 扣费后的成交表现

TWAP 在这 522 笔订单上的等权净 PA 为 **−27.20 bp**。表中最后两列使用同一次 TWAP 回测作共同基准。均值按三个已锁定种子等权计算，每个种子内部先对同一批订单等权计算，差值使用未舍入的数字。

| 种子 | Vanilla 净 PA（bp） | B+F 净 PA（bp） | B+F 减 Vanilla（bp） | Vanilla 减 TWAP（bp） | B+F 减 TWAP（bp） |
|---|---:|---:|---:|---:|---:|
| 42 | −19.58 | −17.43 | +2.16 | +7.61 | +9.77 |
| 43 | −20.76 | −19.39 | +1.38 | +6.44 | +7.81 |
| 44 | −19.17 | −19.94 | −0.76 | +8.03 | +7.26 |
| **三种子平均** | **−19.84** | **−18.92** | **+0.92** | **+7.36** | **+8.28** |

**费用解释了两类强化学习策略相对 TWAP 的领先。** 三种子平均扣费前 PA 分别为 Vanilla −4.42、B+F −3.91、TWAP −0.14 bp。三者平均实际费用分别为 15.42、15.01、27.06 bp。B+F 相对 Vanilla 的 +0.92 bp 中，约 +0.51 bp 来自成交价格变化，+0.41 bp 来自费用节省。七组的平均成交完成率均为 99.72%，每组均有 522 笔成交，零成交订单为 0。七组在同一笔 SH600011 卖单上的模拟成交量超出目标约 0.27 股，在原模拟器的浮点容差内，统计保留原始成交量。

**结论取决于订单如何加权。** 按项目主指标逐单等权，六个权重的净 PA 均高于 TWAP。若改用母单目标金额作为权重，TWAP 为 −16.49 bp、Vanilla 三种子平均为 −22.83 bp、B+F 为 −20.45 bp，TWAP 在此口径领先。SH600010 占本季度目标金额的 64.0%，金额加权结果更受该股票影响。目标金额使用相同的母单数量乘以共同基准价。[七组指标](holdout_2022q1/summary.csv) · [逐单配对结果](holdout_2022q1/paired_orders.csv)

以交易日为单位有放回重抽 20,000 次，每次保留当日所有股票与三个配对种子。B+F 减 Vanilla 的三种子平均差为 **+0.92 bp，95% 区间 [−5.76, +8.56] bp**。这衡量固定六个权重在这 58 个交易日上的波动。该区间同时容许落后和领先，三个固定种子、单个季度所提供的证据仍有限。[各种子的费用拆解与区间](holdout_2022q1/paired_seeds.csv) · [逐日差值](holdout_2022q1/paired_days.csv)

![三个种子在验证窗口及样本外窗口的 B+F 相对 Vanilla 差值，水平线为样本外按交易日重抽样的 95% 区间](holdout_2022q1/validation_holdout.png)

### 复现样本外回测

在 `Optimized` 目录的 PowerShell 中运行以下命令。第一步生成或核验已保存的数据，第二步评估未完成的策略并汇总。只重算图表时，可把第二步的 `evaluate` 换成 `summarize`。[回测入口](../code/holdout_q1.py)

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
.\.venv\Scripts\python.exe code\holdout_q1.py prepare
.\.venv\Scripts\python.exe code\holdout_q1.py evaluate
```

## 已完成的验证集复验命令

以下是种子 43、44 的原始复验命令，保留供复现。四组训练和验证均已完成。

```powershell
Set-Location -LiteralPath 'E:\HKU\Sem1\ARIN7101\Final\qlib-RL-trading\Optimized'
foreach ($seed in 43, 44) {
    foreach ($screen in 'baseline', 'bf') {
        $run = "runs\confirm_${screen}_${seed}"
        $check = Join-Path $run 'validation_net_ranking'
        $status = Join-Path $run 'status.json'
        if (-not (Test-Path -LiteralPath $run)) {
            .\.venv\Scripts\python.exe -u -W "ignore:The behavior of:FutureWarning:qlib.rl.order_execution.simulator_simple" code\train.py --screen $screen --seed $seed --run-dir $run
            if ($LASTEXITCODE -ne 0) { throw "训练中断 $run" }
        }
        if (-not (Test-Path -LiteralPath $status) -or (Get-Content -Raw $status | ConvertFrom-Json).phase -ne 'complete') { throw "训练未完成 $run" }
        if (-not (Test-Path -LiteralPath (Join-Path $check 'selection.json'))) {
            if (Test-Path -LiteralPath $check) { throw "验证目录已有部分结果，请为本次验证指定新的输出目录 $check" }
            $oldCuda = $env:CUDA_VISIBLE_DEVICES
            try {
                $env:CUDA_VISIBLE_DEVICES = '-1'
                .\.venv\Scripts\python.exe -u code\validate.py --run-dir $run --by-size --output $check
                if ($LASTEXITCODE -ne 0) { throw "验证中断 $check" }
            } finally {
                if ($null -eq $oldCuda) { Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue } else { $env:CUDA_VISIBLE_DEVICES = $oldCuda }
            }
        }
    }
}
```
