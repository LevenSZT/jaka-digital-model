# 第 19 阶段 · 释放修正、静置检测及弧形件台架复核

离线实验，沿用第 18 阶段的输入资产、两套 RCM 和真实 CAD 钳瓣。无需更改默认网页、URDF 或关节快照。使用原项目的 Python 虚拟环境、CAD 及 configs/dual_lab.zip。项目仓库不包含所有本地仿真资产。

## 从项目根目录运行

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:OPENBLAS_NUM_THREADS = "1"
$env:PYTHONUTF8 = "1"
$e = "experiments/patch_release"
$single = "outputs/release_one_" + (Get-Date -Format yyyyMMdd_HHmmss)
& $py -B "$e/release.py" $single C7 100 .85 1.5 7 y7.00 y6.95 y7.05
& $py -B "$e/release.py" $single C7 100 .85 1.1 7 clean delay noise both
& $py -B "$e/arc_bench.py" "$single/arc"
& $py -B -m pytest -q -s -p no:cacheprovider experiments
```

全批命令耗时较长，依次重算 36 个柔性片试验和 16 条双弧形件路线。完整重算使用新路径。已有全批可单独执行 --verify，复核记录覆盖与反馈、静置判据并刷新表格和图像，不再运行物理仿真或碰撞检查。

```powershell
$batch = "outputs/release_batch_" + (Get-Date -Format yyyyMMdd_HHmmss)
& $py -B "$e/batch.py" $batch
& $py -B "$e/batch.py" $batch --verify
& $py -B "$e/play.py" $batch
```

## 怎样读数据

- release.py 的参数为输出目录、RCM 配置、物理步长 µs、摩擦参数、起点 X 偏移 mm（本批一位小数）、每边节点数与策略。固定模式 y6.95 代表修正量 (−1, −6.95) mm。以开钳起点为零，用 40 ms 三次平滑插值过渡到该修正量。目标在台架坐标系中保持 (21, −32) mm。
- clean 使用上一阶段的混合策略。delay 取 30 ms 历史中最早的 20 ms 作为控制输入。noise 为位置各轴添加标准差 0.1 mm 的独立高斯噪声，为每侧法向力添加标准差 0.005 N 的噪声并将负值截为零。both 同时启用两项扰动。种子 1901，在相同长度的测量窗口复用同一噪声实现。切向速率与接触标记未加噪。评价仍使用未扰动的物理记录。
- trace.npz 从开钳前 30 ms 起记录各物理步。列定义见 patch_stability/study.py 中 row 的构造。若原静置检查未通过，从同一开钳前状态再运行并额外观察 500 ms，逐样本核对原轨迹。frames.json 和 path.npz 均截止原终点。
- stability.RestMonitor 每次接收 5 ms 的物理步，连续 100 ms 全部有台面支撑、无钳瓣接触且中心 XYZ 各轴极差严格低于 0.2 mm 时返回 True。随后如果条件失效，会立即在下一个 5 ms 检查点撤销。它用于逐段回放分析，未提前终止操作。原试验的最后 50 ms 判据不变。
- runs.csv 中 first_stable_ms 是首次确认时刻，stable_since_ms 为最后一次连续稳定的起点（以确认时刻记），revoked 为撤销次数。extra_ms 是相对原计划终点需要补充的观察时间。以上时间均以开钳开始为零或参照说明。retouches 为首次完全脱离后重新发生接触的次数。plate_ms 可为负，down_mm_s 是触台前 1 ms 平均中心向下速度。若高频记录开始时已经触台，则用 5 ms 回放帧估计，plate_source 记为 frame_5ms。
- review.rank 只比较 +1.5 mm、μ=0.85、7×7 节点、两组 RCM × 三档步长齐全的候选。先按物理、几何、目标和原终点稳定全部合格的组数排序，再比最坏误差和均值。+1.4 mm 另做复核，不参与排序。5 mm 是实验比较阈值。
- arc_bench.py 按 dual_lab.Lab 原判据复测 16 条已打包路线并对照轨迹摘要。right_motion_mm 是以约 40 ms 周期及阶段结束帧记录的右器械刚体原点相对首个记录的最大位移。right_contact 来自每个物理步的接触检查。模型仅左侧双瓣有执行器，右侧是电钩。此处未新增接收钳或完成双钳交接。
- 结果依赖仿真接触模型和初值。不同网格、采样时钟、材料设置无法直接互换。新动作未发布至实机，未重新选择 RCM。
