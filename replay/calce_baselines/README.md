# CALCE 主窗口基线复验

如需在论文保留 CALCE 多模型对比表，使用此包，其他分析无需等待。此包从 CS2_35 至 CS2_38 的原始 ZIP 重建主窗 3.70–4.00 V，沿用容量补验的放电前计数器基准。正式训练前会按电芯核对记录 ID 和 float32 目标值的哈希，确保与补验的 2401 条离线质控记录一致。校验值不参与拟合。原四颗按电芯留一，校准方法和模型配置沿用 Exp01。比较限于通过标签跳变筛查的记录。外部电芯、Oxford 和双窗无需重跑。

沿用原 Exp01 环境，需安装 PyTorch、xgboost 及 requirements.txt 的依赖。将压缩包放在 datasets 的同级目录后执行。

```bash
unzip CALCE_baselines.zip
cd CALCE_baselines
python -u run.py smoke --id smoke_calce_baselines --device cuda
```

冒烟输出 Verified smoke 后启动正式任务。

```bash
nohup python -u run.py full --id calce_baselines --device cuda > baseline.log 2>&1 &
tail -f baseline.log
```

如原始文件不在 ../datasets，需在每次启动时追加 --data 指定绝对目录。中断后用同一个正式命令加 --resume。正式 84 个外层任务，神经网络 250 轮，种子 42、43、44，传统模型只跑种子 42。结束时自动验证，也可运行下列命令。

```bash
python verify.py runs/calce_baselines_COMPLETE.zip
```

回传 runs/calce_baselines_COMPLETE.zip。main.csv 内的 RMSE、MPIW 和 Winkler 使用 0–1 SOH 尺度，换算到百分点需乘 100，PICP 乘 100 为百分数。旧标签的 CALCE 主表和本次表分开归档。LightTCN 也在相同训练脚本下重跑，避免将不同训练实现直接合并。
