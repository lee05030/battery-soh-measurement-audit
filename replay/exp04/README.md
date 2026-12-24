# Exp04　同条件重训 SG 和 PAVA

## 在原 GPU 服务器运行

把本压缩包与 datasets 放在同一层。保留原始的 CS2_35.zip、CS2_36.zip、CS2_37.zip、CS2_38.zip 和 Oxford_Battery_Degradation_Dataset_1.mat，不解压四颗电芯。输入哈希见 raw_sha256.json。无需历史结果、外部电芯或网络连接。推荐沿用 Exp03 的 CUDA PyTorch 环境。新环境可使用 Python 3.11，先装与 GPU 驱动兼容的 PyTorch，再运行 python -m pip install -r requirements.txt。

~~~bash
unzip MST_Exp04.zip
cd MST_Exp04
nohup bash run_server.sh ../datasets > exp04.log 2>&1 &
tail -f exp04.log
~~~

脚本先检查 CUDA，自动跑 smoke、full 和结果核验，前一步失败会停止。可把 ../datasets 改成绝对路径。Ctrl+C 只退出 tail。中断后先确认旧进程已停止，在同一目录重新执行下面一行。请不要让两个进程写同一目录。

~~~bash
nohup bash run_server.sh ../datasets >> exp04.log 2>&1 &
~~~

恢复会检查代码、输入、设备、库版本和已完成的外层任务。更换环境请单独指定新的 --output。只需回传 **runs/exp04_COMPLETE.zip**。保留服务器上的 runs/exp04，权重 .pt 与特征 X.npy 不在回传包里。smoke 和 PARTIAL 结果不进入论文。异常可回传 exp04.log 与 PARTIAL 包排查。

可选的分步命令如下。check_inputs 会重新读取全量原始记录，仅供诊断，无需每次都跑。

~~~bash
python -Bu check_inputs.py --data ../datasets
python -Bu run.py smoke --device cuda --data ../datasets --resume
python -Bu run.py full --device cuda --data ../datasets --resume
python -Bu verify.py runs/exp04_COMPLETE.zip
~~~

## 预先确定的对照与口径

|数据|三种独立重训的重建方式|每个模型训练轮数|外层留一电芯后的内层模型数|
|---|---|---:|---:|
|Oxford 1 Hz|PAVA、SG-21 20 s、SG-301 300 s|200|7|
|同一批 Oxford 抽稀 15 倍|PAVA、SG-21 300 s、SG-11 150 s|200|7|
|CALCE 约 30 s|PAVA、SG-21 600 s、SG-11 300 s|250|3|

按每个采样方案分别训练，不能与旧的冻结模型直接相减。每组分别训练 clean 和 augmented，用同一批权重比较 QR、normalized（干净 CQR-r）、mixed 和 quality。质量分段按原始电压二阶差分估计，分界为 1.5 和 3.5 mV，样本少于 40 或不足两芯回退到混合校准池。正式种子为 42、43、44。折内初始种子还加上测试电芯序号乘 1000 与内层折序号，三种方法一致。共 360 个外层任务、2,232 次内层训练。冒烟仅用每组前三颗电芯的少量记录、1 个种子、1 轮，不能据此估计正式耗时。

- Oxford 固定 517 条 Jump-QC 记录。CALCE 从 2,474 条 Eligible 中划出 2,403 条 Protocol-QC 与 2,401 条 Jump-QC，分别单独统计。Protocol-QC 低于 80% 有 121 条。该筛选使用充电末端信息。共同训练与校准基础集为 Jump-QC 中三法都能提取的干净记录。测试时保留各方法的失败记录。不同采样方案的共同集分别确定。
- 对同一原始记录使用相同扰动，先加噪再抽稀。训练、混合校准、剂量排列使用 803、804、805 三个独立随机流，测试用 42 加扰动序号。训练时每条记录每轮从原始、1、2、5、10 mV 五个预计算版本中等概率抽取。任一方法在该剂量失败时三法同时回退到各自干净版本。混合校准每条记录分配一个剂量，三法共同成功才保留。测试每种非零高斯噪声各 5 次，另有原始记录、±2 与 ±5 mV 固定偏置。
- 重点查看 5 mV 下 augmented + quality，另报 10 mV、干净训练和全部校准方式。优先比较 paired 的 RMSE、PICP、MPIW、Winkler，使用每个方案内三法共同成功的测试记录。再看 own 的 yield_pct 和 cop_pct，分母为该队列全部尝试，提取失败计作未覆盖。own 的 RMSE 与 PICP 只代表各自成功子集。paired 的 yield 和 cop 是交集诊断，不能当作实际方法产出率。分别按全阶段和 lt80 报告。不存在成功记录的条件指标标为缺失，报告 scored_cells 和可用条数。
- 先在电芯、种子、扰动内计分，平均扰动后等权平均电芯，再平均三个种子。最低覆盖为逐芯平均扰动和种子后的最小值。点误差、宽度、Winkler 用 SOH 百分点。deltas.csv 与 deltas_cells.csv 为左侧减右侧，负 RMSE 差代表左侧更小。summary.csv、cells.csv、cells_seeds.csv、seeds.csv、draws.csv 可逐级复核。attempts_total 与 used_total 是逐芯取扰动和种子平均后加总的记录数。
- input 下保留原始记录索引、各剂量有效性和回退标志。folds 下保留数据划分、损失曲线、折外预测、校准裕量、逐记录预测及指标。manifest.json 和 source.zip 记录环境与本次代码。校验包括源文件和逐折哈希、折间隔离、校准记录、有效掩码、预测完整性和最低覆盖率复算。
