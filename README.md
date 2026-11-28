# Zhuojun 的 OPDS 优化与消融实验

本实验基于小组的 `opds/experiment-20261118` 分支（提交 `73206d8`），用于优化 Qlib OPDS 订单执行模型、调整训练参数并开展消融实验。
报告在 `Optimized/results/briefing`
| 目录 | 用途 |
| --- | --- |
| [Vanilla/](Vanilla/) | 小组原实验的完整快照，包含代码、配置、固定订单、模型检查点和回测结果，作为比较基线。复现步骤见[原模型说明](Vanilla/README.md)。 |
| [Optimized/](Optimized/) | Zhuojun 的实验工作目录，初始内容与 Vanilla 完全相同。在这里修改代码和配置，训练模型并保存实验结果。 |

## 小组交接

- [消融与样本外实验报告](Optimized/results/factorial_seed42.md)汇总了 B、D、F 八种组合、三个种子和 2022 年第一季度的 522 笔模拟卖单。查看结果可以直接打开[七组指标](Optimized/results/holdout_2022q1/summary.csv)和[逐单配对结果](Optimized/results/holdout_2022q1/paired_orders.csv)。
- [训练入口](Optimized/code/train.py)、[验证选权入口](Optimized/code/validate.py)和[样本外回测入口](Optimized/code/holdout_q1.py)位于 `Optimized/code/`。[冻结清单](Optimized/results/holdout_2022q1/protocol.json)给出了六个最终权重相对于 `Optimized/` 的路径和 SHA-256。
- 汇报材料包括[英文 PPT（Inky 蓝灰版）](Optimized/results/briefing/PPO_Order_Execution_Zhuojun.pptx)和[英文讲稿及中文翻译](Optimized/results/briefing/Recording_Script_EN_ZH.txt)。

## 开始实验

从仓库根目录进入实验目录，安装依赖并校验数据：

```powershell
cd Optimized
.\setup.ps1
.\run.ps1 -Stage verify
```

训练入口是 `Optimized/run.ps1 -Stage train`，新训练的权重保存在 `Optimized/runs/train_<时间>/`。初始的 `Optimized/models/` 和 `Optimized/results/` 均来自小组原实验。比较新模型时，以 [Vanilla 的回测结果](Vanilla/results/comparison.csv) 为基准，沿用同一批 540 笔测试订单和相同的交易费用设置。
