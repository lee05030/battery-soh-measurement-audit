# LightTCN-CQR-r 服务器复现实验包

目标是从 CALCE 与 Oxford 的原始文件独立验证局部充电 SOH 估计。两个数据集分别建模、分别做留一电芯评估。实验不载入旧缓存、旧权重或历史指标。所有出图和汇总都只使用本次输出。

## 1. 上传与准备

解压 LightTCN_server.zip。另把下列五个原始文件原样放入同一目录，例如 /data/battery。CALCE 的 zip 保持原样，文件名区分大小写。

```text
/data/battery/
  CS2_35.zip
  CS2_36.zip
  CS2_37.zip
  CS2_38.zip
  Oxford_Battery_Degradation_Dataset_1.mat
```

建议使用独立的 Linux 环境，Python 3.10 或 3.11，并预装与驱动匹配的 PyTorch，推荐 2.8。下列命令在解压目录中执行。先确认服务器能看到 CUDA，避免长任务意外落到 CPU。项目不自动切换系统驱动或现有 PyTorch。

```bash
cd LightTCN_server
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m pip install -r requirements.txt
python -m pip check
bash start.sh /data/battery exp01
```

若使用全新 CPU 环境，可先安装 `python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu`，再安装 requirements.txt。CPU 运行命令为 `DEVICE=cpu bash start.sh /data/battery exp01`。CPU 正式训练可能很久。

启动脚本默认使用一张可见 NVIDIA GPU，按顺序执行文件与设备检查、单轮小样本测试、完整正式实验。测试与正式数据目录彼此隔离。任何一步失败都将停止。单个实验编号只运行一个进程。远程 SSH 可能断开时，可直接用下面的后台命令替代上面的最后一行。两种启动方式只选一种。

```bash
CUDA_VISIBLE_DEVICES=0 nohup bash start.sh /data/battery exp01 > exp01.log 2>&1 &
tail -f exp01.log
```

如需仅验证环境，先执行 `python run.py check --data /data/battery --device cuda`。对照 raw_sha256.json 检查五个文件。哈希不同先检查上传完整性。确需不同来源版本时，使用下面的分步命令并在每条命令末尾加 `--allow-different-data`。新文件必须沿用相同文件名和字段结构。

## 2. 进度、中断与返回

- 正式进度见 `runs/exp01/status.json` 和 `runs/exp01/run.log`。正式计划含 368 个外层任务，同一任务可能训练多个内层模型。各任务时间不同。单轮测试仅验证流程。
- 已进入正式训练且原进程已退出时，用 `bash start.sh /data/battery exp01 --resume`。每个完成的外层折有校验记录，未完成或文件损坏的折重跑。预处理未完成时从原始数据重新提取。完整性检查覆盖代码、环境、数据和设置。更换这些内容时使用新编号。
- 如果只跑了测试且正式目录还未创建，直接执行下面的 full 命令。正式实验要从头再跑时用全新编号，例如 exp02。不要复制旧的 runs 目录。
- 等待出现 `Verified full`，再回传 **runs/exp01_COMPLETE.zip**。无需再传原始数据或 smoke 包。命令行可额外执行 `python verify.py runs/exp01_COMPLETE.zip`。该工具仅依赖 Python 标准库，会读取整个包，复核压缩完整性、任务清单、数据划分、RMSE 和适用的 PICP。
- 发生错误时先保留日志。进程退出后执行 `python run.py collect --id exp01` 可打包已完成部分，回传 `runs/exp01_PARTIAL.zip` 和控制台报错。若在建立运行目录前就失败，只需回传控制台日志。回传包包含电池派生特征和预测，请按数据使用条件保存。

### 不通过 Bash 的分步运行方式

```bash
python -u run.py smoke --data /data/battery --device cuda --id smoke_exp01
python -u run.py full --data /data/battery --device cuda --id exp01
```

可在 full 命令末尾加 `--save-weights` 保存主模型每个内层网络及训练归一化统计，只留在服务器。续跑时也需加该选项。默认包不包含权重。可用 `--output /path/to/runs` 指定输出根目录，续跑及 collect 时使用同一个目录。CPU 可将 cuda 改为 cpu。Windows 可直接用 Python 命令并替换路径。

## 3. 预先确定的实验设置

| 模块 | 正式方案 |
|---|---|
| 数据与标签 | CALCE CS2_35–38 共 4 颗，放电容量在各工作簿的 Cycle_Index 内按最大值减最小值计算，除以 1.1 Ah。Oxford Cell1–8 以 C1dc 绝对容量最大值除以 740 mAh。Oxford 是每 100 个驱动循环一次的表征记录 |
| 数据审计 | CALCE 放电电流小于 −0.1 A，至少 10 点。充电电流大于 0.40 A，至少 15 点，电压跨度至少 0.30 V。SOH 在 (0.40,1.08]。各窗口用前至多 5 个候选 SOH 的中位数初始化，距上次保留值超过 0.08 时剔除。该规则依赖标签，仅用于离线质控，报告剔除数量及影响 |
| 输入 | 主窗口 3.70–4.00 V，按电压重采样 100 点，不外推。三通道为 ΔQ、SG 一阶导数 dQ/dV、电压网格。SG 窗长 11，三阶多项式。每个内层模型仅用对应训练电芯拟合标准化参数 |
| 划分 | 外层留一电芯测试，分位数网络在其余电芯上轮流留一校准，汇总折外预测。测试分位数在 K=3 或 7 个子网络上等权平均。两套数据分别运行，不据此声称跨数据集迁移 |
| 训练 | 深度模型分别运行种子 42、43、44，训练 250 轮，batch 64，AdamW，初始学习率 0.0015，权重衰减 0.00001。分位数网络用余弦退火与三个 pinball 损失，MC Dropout 用恒定学习率和 MSE。实际内层种子为基础种子加 1000×测试电芯序号加内层序号，序号从 0 开始 |
| 对比模型 | Ridge、GPR、XGBoost 固定设置各跑一次，使用 ΔQ 和 IC 各自的统计量与每 20 点采样值。LSTM、MS-CNN-ECA 和 LightTCN 使用一致的校准协议。MC Dropout 保持 BatchNorm 冻结，采样 50 次，报告均值 ±1.95996 倍采样标准差，未另加观测噪声项 |
| 校准与消融 | LightTCN 分位数为 0.025、0.5、0.975，逐样本排序。相同网络输出比较 QR、标准加性 CQR 和宽度归一化 CQR-r。另训练去 IC、去空洞卷积版本。校准按第 ceil(0.95×(n+1)) 个次序统计量取值，宽度下限 0.0001，反转区间合并至中点 |
| 电压窗口 | 三个附加窗口 3.60–3.90、3.80–4.10 和 3.75–3.95 V 均独立重新提取及训练。在各自有效集和四窗口共同测试记录上分别汇总。共同测试集不能消除训练样本差异 |
| 原始电压误差 | Oxford 独立实验，种子 42、200 轮。使用与主窗口相同的清洁样本，重新训练及校准一次，仅改变测试电压，重新执行插值和 SG 微分。白噪声标准差 1/2/5/10 mV，系统偏置 −5/−2/+2/+5 mV。不同电芯和记录使用独立随机流，同一记录不同强度复用同一标准随机扰动。以本实验的 0 mV 为对照，每个条件一次扰动，成功率分母为清洁窗口有效记录 |
| 特征扰动 | 另在两套数据的主模型测试阶段向 ΔQ 和 IC 通道加入 40/30/20 dB 白噪声。该试验独立于前述原始电压误差 |
| 效率 | 批量 1，CPU 单线程，预热 20 次后重复 100 次，报告均值、中位数及 P95。分位数网络测 K=1/3/7 前向、排序及集成，MC Dropout 测 50 次采样及均值与标准差。使用合成输入，不包含原始数据处理、标准化和校准后处理，也不代表 BMS 实机延迟 |

## 4. 回传包内容

| 文件 | 含义 |
|---|---|
| manifest.json、source/、run.log | 实验设置、软件与设备、数据和源码哈希、运行源码与日志 |
| records.csv、counts.csv、features.npz | 每条原始记录的文件与循环号、各窗口保留状态、数量、派生特征。用 dataset、cell、record 关联。record 是电芯内原始记录序号 |
| splits.csv、folds/ | 每折训练与校准电芯、耗时、损失轨迹、折外三分位数及真值、逐点测试预测、校准量和校验文件 |
| predictions.csv.gz、metrics_per_fold.csv、metrics_per_seed.csv | 所有条件的预测、逐折与种子级指标。表格模型只运行一次，缺失的区间分数和单种子标准差留空 |
| main.csv、summary.csv、per_cell.csv | 主对比及消融、所有条件汇总、逐电芯结果 |
| stages.csv、stages_by_cell.csv | 按真实 SOH 分为 ≥90%、80% 至不足 90%、低于 80%。每颗电芯在该阶段不足 3 条时跳过，另报参与电芯数与记录数 |
| voltage.csv、feature_noise.csv、window_all.csv、window_paired.csv、window_paired_folds.csv | 原始电压、特征扰动、窗口分析及共同测试记录结果 |
| efficiency.csv、figures/ | 推理效率、Fig. 2–5 矢量 PDF 和 300 dpi PNG。Fig. 3 使用种子 42，Oxford 分页展示全部电芯。Fig. 4 仅用原始电压扰动实验。Fig. 5 使用各模型平均值 |

SOH、RMSE、MAE、PICP 以比例存储，RMSE 和 MAE 乘 100 后是 SOH 百分点。MAPE 列已经是百分数。MPIW 为平均区间宽度，PINAW 使用各评估组真值范围归一化。先在单电芯上计算指标，再对电芯等权平均，最后计算种子间均值和样本标准差。阶段和窗口样本数按单个种子计，同一记录不因重复训练多计。校准使用循环级折外分数，数据存在电芯内相关性。95% 是目标覆盖率，报告经验覆盖率，不能推出任一新电芯都严格满足该水平。

## 5. 数据署名

论文中请引用 CALCE 原始数据来源、Oxford Battery Degradation Dataset 1 数据集及其附带 Readme.txt 指定的 Birkl 博士论文。保留原始数据文件和使用说明。对外发布前另行核对数据许可。
