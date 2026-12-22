# 第 17 阶段 · 柔性片的定点放置

研究开钳前后的腕部轨迹对柔性片最终落点的影响。只运行离线仿真。C7、R7 表示两组双臂 RCM 与起始关节，均为左臂执行、右臂停驻。复用 [整臂路径与接触实验](../rcm_patch/README.md) 和 [第 16 阶段](../patch_stability/README.md) 的本地模型、材料和规划输入。仓库不分发 CAD 或历史轨迹，需先备齐原项目资产。

## 运行

在项目根目录打开 PowerShell。新实验请使用新路径。单组命令按顺序进行仿真、几何审查、汇总和三维回放生成。打开 replay.html 可离线拖动视角、切换进程和查看 XY 轨迹。

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:OPENBLAS_NUM_THREADS = "1"
$env:PYTHONUTF8 = "1"
$e = "experiments/patch_placement"
$out = "outputs/placement_" + (Get-Date -Format yyyyMMdd_HHmmss)
& $py -B "$e/placement.py" $out C7 100 .85 0 arc
& $py -B "$e/check.py" $out C7_100_0.85_+0.0_arc
& $py -B "$e/report.py" $out
& $py -B "$e/show.py" $out C7_100_0.85_+0.0_arc
& $py -B -m pytest -q -s -p no:cacheprovider experiments/rcm_patch experiments/patch_stability experiments/patch_placement
```

整批复算用下列命令。matrix.csv 记录参数组合及需要做几何复核的组，audit=1 表示安排复核。复算先执行 40 组短预览，再串行运行 67 组完整仿真和 26 组路径复核，耗时较长。已有试验可单独执行 --verify 检查目录覆盖并从原始记录重算汇总，该选项不会重新跑仿真或碰撞检测。

```powershell
$batch = "outputs/placement_batch_" + (Get-Date -Format yyyyMMdd_HHmmss)
& $py -B "$e/reproduce.py" $batch
& $py -B "$e/reproduce.py" $batch --verify
& $py -B "$e/show.py" $batch C7_50_0.85_+0.0_arc R7_25_0.85_+0.0_arc C7_100_0.85_-1.5_arc C7_100_0.85_+1.5_arc C7_100_0.85_+1.5_across C7_100_0.65_+0.0_openY
```

对比图使用 `& $py -B "$e/plot.py" $batch $prior`，其中 $prior 指向第 16 阶段结果根目录。需要两组 RCM、三档步长的 0.85_0.410_old 记录及 audit.json。绘图使用 Matplotlib 和中文字体。

## 参数与数据流

- placement.py 的位置参数为输出目录、RCM 组合、积分步长（100、50、25 µs）、薄片摩擦参数（0.65 或 0.85）、起点 X 偏移（mm，本批保留一位小数）、一项或多项动作名。新起点在创建 MuJoCo 模型前设置，抓取点跟随起点。所有组的台架目标都是 (21, −32) mm。
- PROFILES 中每个四元组给出腕部最终 X、Y 修正量及起止时刻。提起开始为第 0 拍，每拍 5 ms。将区间进度 u 限制到 [0,1]，用 w = u²(3−2u) 平滑插值，偏移量为 (起点偏移 × (1−w) + dx × w, dy × w)。arc 在开钳的前 40 ms 内切换到 (+1, −5) mm。across 使用 (−1, −7) mm。control 在横移时回到原轨迹。
- μ=0.85 或 common 系列使用 old 配置（闭合 0.410 rad、下放末端 Z 偏移 −2 mm、开钳时升高 2 mm），其余使用 short（0.418 rad、Z 偏移 +3 mm、开钳不升高）。下放均为 180 ms，开钳为 85 ms。动作选择使用已知的输入参数，未实现材料自动识别。
- study.plan 在逆运动学之前修改腕部轨迹。study.trial 仅共享相同 RCM 组、时间步、摩擦、闭合角、初始片位置、阶段序列、腕部位姿和控制前缀的物理状态。screen.py 的预览只运行到返回开始后 80 ms，不计入完整结果。
- path.npz 保存关节路径与台架变换，frames.json 保存每 5 ms 的接触与节点位置，result.json 保存物理判据，audit.json 保存离散几何检查。check.py 用 URDF 正运动学对照 MuJoCo 铰链，再调用 experiment.audit。没有更换原有仿真碰撞排除表。
- runs.csv 中 contact 汇总夹持、搬运、释放、静置等物理检查。geometry 留空表示未审查。qualified 要求两项均通过且末帧 49 节点均值的平面误差不超过 5 mm。failure 可同时含多个原因，target 表示超差，unaudited 表示未复核。after_open_ms 统计撤离开始后的接触时长，retouch_frames 统计开钳首次无接触帧之后又接触的帧数。两者时间窗不同。summary.json 仅针对步长齐全的组计算最大误差和落点两两最大间距。
- 5 mm 是本次研究比较阈值。μ、弹性、铰链和接触力均未经实物标定。离散路径检查不能保证采样间无碰撞。材料变化、起点变化和步长敏感性须独立复核，不能据此判定最优 RCM 或实机性能。
