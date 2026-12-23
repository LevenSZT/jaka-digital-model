# 第 22 阶段 · 低摩擦搬运的下放前反馈

保持第 21 阶段的 C7 左钳、台架、目标 (21, −32) mm、搬运预补偿 (+4,+4) mm、0.418 rad 闭合指令、180 ms 下放、+8 mm 高度参数与开钳指令。右侧电钩停驻。所有动作在离线 MuJoCo 柔性片台架进行，不连接实机。场景来自已有模型，使用 CAD 钳瓣，薄片无固定附着。

## 执行

从具备原项目模型和虚拟环境的仓库根目录运行。全量模式需要一个尚不存在的目录。可在完整记录上使用 --verify 重新生成汇总与回放。

```powershell
$env:PYTHONUTF8="1"
$env:OPENBLAS_NUM_THREADS="1"
$py=".\.venv\Scripts\python.exe"
& $py -m pytest -q -s -p no:cacheprovider experiments
& $py experiments/patch_adaptive/verify_adaptive.py outputs/adaptive22
& $py experiments/patch_adaptive/verify_adaptive.py outputs/adaptive22 --verify
```

可附加 `--previous <第21阶段完整目录>`，要求清单内所有文件均存在且哈希匹配。此模式保留四份已有原轨迹作为基准（案例 0、2、9、10），其余 33 份物理仿真重新执行。独立执行将计算全部 37 份记录。原始文件不会被改写。单独复核案例 1 时可运行

```powershell
& $py experiments/patch_adaptive/adaptive.py outputs/probe22 1 fixed feedback constant vector
```

批量运行按 `adaptive.CASES` 与 `verify_adaptive.laws` 组织，多个策略可以共享同一次下放前的物理检查点。分批运行可用不同进程，避免同一进程内多个线程同时改变工作目录。每条记录有唯一名称。

## 策略与限制

- fixed 沿用原轨迹。constant 在双瓣持续接触时额外沿 X 修正 −3 mm。feedback 按信号仅修正 X。vector 同时修正 X、Y。所有策略的开钳命令保持不变。修正从下放开始平滑施加，持续至撤离，然后回到同一初始姿态。
- `patch_stability/study.py` 增加可选 lower_plan 回调，和旧 release_plan 分开使用。`patch_grip/grip.py` 在原腕部路径上叠加五次平滑插值，位置、速度、加速度在修正两端接续，不改原关节限位与接触判据。旧入口默认参数未改变。
- 控制时刻是横移结束后的下放起点。仿真向策略提供此前 40 ms 的物理步，实际使用最近 10 ms 的薄片中心坐标、双瓣接触计数、力加权切向速率。未读取真实摩擦参数、网格编号、未来接触或末态。时间步只决定采样个数。使用仿真可观测量，未标定真实传感器。
- 记 e = 平均 X − 21，d = 平均 Y + 28，单位 mm。d 反映相对名义横移位置的偏移。S 为三次平滑阶跃，区间外分别截断为 0 和 1。权重 w = S(d,4.55,4.95) × (1−S(d,5.35,5.75)) × (1−S(v,3.05,3.30))，v 为切向速率 mm/s。它是根据第 21 阶段样本选择的经验范围，不能用来反推摩擦系数。
- X 修正量为 −w × clip(1.35e, 0, 3.5) mm。双轴版本在 X 修正有效时附加 −w × clip(0.50d, 0, 2.8) mm。最近 10 ms 未持续双瓣接触时不额外修正。此时仍按原物理判据判断试验。一次性反馈尚未建模实机计算时延和测量噪声。
- 案例 0–2 为原三个设计起点。3、4 检查 +0.9 和 +1.3 mm 两个新起点。5–8 检查时间步、网格。9、10 为较高摩擦下的对照。四策略同时比较仅限 9×9、100 μs、μ=0.80 的五个起点。双轴版在单轴结果后加入，另做 50 μs、11×11 复核，未覆盖全部条件。各组合是确定性仿真，不能估计真实成功概率。

## 复核

- `runs.csv` 逐条列出物理验收、采样几何审计、末态节点均值的平面误差、全程双瓣接触与 100 ms 静置观察。qualified 沿用原物理、几何和 5 mm 阈值。旧模板的 case 和 args 不含全部覆盖参数，复核按 params、transfer_bias_mm、lower_x_mm、lower_y_mm、command_mm 与真实动作序列执行。缺省的下放修正按零处理。
- `pairs.csv` 按相同任务比较。验证器重算反馈和完整轨迹，逐值核对下放前所有物理步、关节、控制和台架变换，零动作时还要求完整记录一致。空白项为未执行。gain_mm 表示原误差减去单轴反馈误差。
- `delay_probe.csv` 仅将 11 个原策略的历史观测窗口向前移动，离线重算双轴命令，未模拟延迟下的最终落点。`summary.json` 汇总试验数量和分组结果。
- `placement.png`、`guards.png` 为对照图。`replay.html` 是含本地模型的十组离线回放，分享前需核对模型授权。显示的是 5 ms 帧，精确接触时序以 physics.npz 为准。
