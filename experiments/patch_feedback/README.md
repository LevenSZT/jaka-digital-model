# 第 18 阶段 · 开钳前反馈与静置诊断

只运行本地离线模拟。沿用第 17 阶段的固定台架目标 (21, −32) mm、原物理判据与 5 mm 试验阈值。左臂运动，右臂停驻。每次释放前只决策一次。未部署至设备，未实现实时连续反馈。

## 命令

在项目根目录使用 PowerShell。依赖项目 .venv、原始 CAD 资产及 [第 17 阶段](../patch_placement/README.md) 的运行环境。先试一对带路径审查的完整实验，不需要旧结果。

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:OPENBLAS_NUM_THREADS = "1"
$env:PYTHONUTF8 = "1"
$e = "experiments/patch_feedback"
$out = "outputs/feedback_pair_" + (Get-Date -Format yyyyMMdd_HHmmss)
& $py -B "$e/feedback.py" $out C7 100 .80 1.2 fixed sense --audit
& $py -B "$e/evaluate.py" $out $out
& $py -B "$e/playback.py" $out C7_100_0.80_+1.2_fixed C7_100_0.80_+1.2_sense
& $py -B -m pytest -q -s -p no:cacheprovider experiments
```

完整批次必须把 $prior 设置为第 17 阶段已解压的结果目录。缺少历史数据可先按上一阶段说明复算。完整批次串行执行，建议使用新路径。--verify 只复核结果覆盖、配对记录并刷新表格和图，不重算仿真或路径。

```powershell
$prior = "outputs/space_1218_v17"
$batch = "outputs/feedback_batch_" + (Get-Date -Format yyyyMMdd_HHmmss)
& $py -B "$e/batch.py" $batch $prior
& $py -B "$e/batch.py" $batch $prior --verify
```

## 流程与判据

- feedback.py 的参数依次为输出目录、RCM 方案、积分步长 µs、薄片摩擦参数、X 偏移 mm（本批一位小数）与策略。每条记录单独建目录并拒绝覆盖。μ=0.65 使用 short 和 0.418 rad，其余用 old 和 0.410 rad。抓取前按给定的起点偏移定位，夹持参数预设，未做摩擦识别。
- study.trial 在进入 release 前将 20 ms 的物理记录交给回调。decide 只读取末帧中心误差、双瓣接触率、两侧平均法向力与平均切向速率。切向速率在每个物理步内按接触法向力加权，随后对时间取均值。位置来自 MuJoCo 节点，不代表视觉传感器实测。
- fixed 原样执行固定轨迹。sense 在双瓣接触不足时保持起点横向偏移并判失败。平均法向力之和超过 0.25 N 或平均切向速率超过 4.5 mm/s 时限制修正量。其余在 X 正偏差超过 1.5 mm 时向负 X 修正，否则使用 arc。hybrid 对 cross 分支中 X 偏差至少 2.5 mm、Y 偏差至少 3 mm 的情况改用上一阶段的 across。各阈值来自本轮实验设计，尚未独立标定。
- 开钳前已执行的关节、腕部位姿、开合控制和阶段必须保持一致。后续 40 ms 按三次平滑插值引入修正。多策略可从同一物理状态分支。check.py（上一阶段）复核两臂路径、铰链、RCM、限位、碰撞和奇异值比。
- evaluate.py 检查每对的抓取条件、关节前缀、台架变换与开钳前保存的每个 5 ms 物理帧。优先使用同批 fixed，否则以第 17 阶段的 openY（μ=0.65）、across（+1.5 mm）或 arc 作对照。pairs.csv 中 improvement_mm 为对照误差减去当前误差，正数表示改善。runs.csv 中 qualified 同时要求物理、离散几何及末帧平面距离合格。
- settling.py 单独重现 R7 +1.5 mm 的失败，追加 500 ms 观察。每 50 ms 记录台面支撑样本数、三轴极差与距离，保留原时刻判定。playback.py 仅回放物理及几何通过的轨迹，包含落点超差例。详细物理失败见表格。
- batch.py 定义 24 组完整试验、18 个配对以及另一次延长观察。控制组会被重复使用。不同策略、摩擦、步长及起点混合，不能据此估计现实成功率。当前策略的稳定性不足以替代默认动作。
