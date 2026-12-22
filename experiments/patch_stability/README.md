# 第 16 阶段 · 柔性片下放与释放的稳定性

从项目根目录以 PowerShell 运行。依赖现有 .venv 与 experiments/rcm_patch，离线计算，不控制设备。每个工况目录只能创建一次，换新目录可重算。仿真时间取决于积分步长和处理器负载。

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:OPENBLAS_NUM_THREADS = "1"
$env:PYTHONUTF8 = "1"
$e = "experiments/patch_stability"
$out = "outputs/stability_" + (Get-Date -Format yyyyMMdd_HHmmss)
& $py -B "$e/study.py" $out C7 100 .65 .418 old base short low flat up quick slow
& $py -B "$e/review.py" $out C7_100_0.65_0.418_short
& $py -B -m pytest -q -s -p no:cacheprovider experiments/patch_stability experiments/rcm_patch
```

完整矩阵可用 `& $py -B "$e/reproduce.py" $out` 在**全新目录**中串行计算。它先运行 44 个工况，再复核 16 条路径，生成 runs.csv、comparison.html、replay.html。单条命令为 `study.py 目录 方案 步长微秒 摩擦 闭合弧度 动作名...`。物理失败实验会留下记录，批处理继续。审核时必须检查 contact 和 geometry 两列，几何空白表示未审核。审计异常或积分异常会中止执行。

## 代码与数据说明

- study.py 从第 15 阶段 plan、trial 派生，复用其官方运动链、IK、RCM 投影、CAD 台架与验收阈值。CASES 依次给出下放终点 Z（mm）、下放帧数、开钳回升（mm）和开钳帧数。每帧 5 ms。动作名 old 为第 15 阶段调整方案，base 为其对照，short 只将 base 的下放 220 ms 改为 180 ms。
- 若方案、步长、闭合指令、摩擦、全部前段位姿和控制量逐字节相同，复用横移末端的完整 MjData 副本及历史。各分支独立继续积分至回位静置。未写入薄片节点位置。需要从零复算时，一条命令只传一个动作。
- result.json 为每个物理步汇总判据，frames.json 每 5 ms 保存节点、两瓣位姿、接触状态与法向力，path.npz 存放 17 维关节序列 Q 和从台架到世界的矩阵 H。audit.json 保存选定路径的关节、网格碰撞、杆段、奇异值比和铰链对齐检查。
- review.py 计算水平中心偏差、开钳后净位移、固定材料节点相对铰链的位移和再接触。再接触帧数从首次完全分离后的下一帧起统计，撤离接触帧数从开钳段结束后算起。两者并不等价。早期批次未启用逐步切向速度记录，对应字段留空。新增记录 lower_tangent_mm 是各接触点切向约束速度模按法向力加权后对下放时间积分，混合多个接触位置，不能解释为某个纤维的实际滑移。
- review.py 只传输出目录则重建同步对照，replay.py 生成四条经复核轨迹的 CAD 回放。validate_results.py 接收本轮输出目录和第 15 阶段档案目录，检查帧级一致性、旧文件哈希与 12 个指定工况。所有路径审核均为离散加密几何检查。

