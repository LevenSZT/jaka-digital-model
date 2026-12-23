# 第 20 阶段 · 柔性片夹持与释放

本目录用于离线仿真。沿用第 19 阶段的左侧 CAD 钳瓣、MuJoCo 柔性片、URDF 路径与几何检查。右侧电钩保持原位。C7、R7 代表两套 RCM 方案，均由左钳操作。未修改训练环境、机器人默认参数或关节快照。

## 运行

在有完整本地模型和项目虚拟环境的仓库根目录打开 PowerShell。全量执行会创建新目录，已有同名目录时停止。请保留所有失败样本。为保证数值对照，固定库版本、线程数和输入模型。

```powershell
$env:PYTHONUTF8="1"
$env:OPENBLAS_NUM_THREADS="1"
$py=".\.venv\Scripts\python.exe"
& $py -m pytest -q -s -p no:cacheprovider experiments
& $py experiments/patch_grip/reproduce.py outputs/grip20
& $py experiments/patch_grip/reproduce.py outputs/grip20 --verify
```

`--verify` 要求完整矩阵，重新生成汇总、图表、接收器械清单与回放，保留各试验原始记录。局部试验用独立目录，例如

```powershell
& $py experiments/patch_grip/grip.py outputs/grip_probe C7 100 .85 1.1 9 .418 180 --z 8 --transfer 4 4
& $py experiments/patch_grip/policy.py outputs/grip_probe C7 .85 1.3 10 2002 old blend
```

## 实验与判据

- `reproduce.py` 列出 32 条固定动作和 8 对反馈比较。覆盖 7、9、11 节点边长，位置偏移、下放时间、抓取深度、闭合角、下放终点、开钳动作和搬运偏置。属于针对故障选择的工况，不代表随机成功率。
- `grip.py` 以 5 ms 规划间隔生成轨迹，以 100 或 50 μs 仿真。长度参数为 mm，角度为 rad。目标是台架坐标 (21, −32) mm 的末态节点平均位置。shift 同时移动片和抓取点，depth 仅移动抓取轨迹。z 指腕部轨迹的相对高度参数。transfer 是搬运阶段加入并延续到退出的偏置，command 是开钳时 40 ms 内平滑过渡到的 XY 修正参数。两者均不移动目标或直接设定薄片状态。
- `policy.py` 只使用开钳前的历史。模拟延迟 0–20 ms，seed 为零时无噪声。比较原 hybrid 与平滑插值，失持保护优先。平滑权重为 1 时动作与固定策略相同。未标定实物传感器。
- `evaluate_grip.py` 检查帧、原始物理步、控制与关节轨迹。基准网格三组必须有相同的 Q 与控制。配对比较要求开钳前记录逐值相等。runs.csv 中 contact 为物理判据，geometry 为采样审计，qualified 还需平面误差 ≤5 mm。stable 是更严格的静置观察项，未加入原验收。lower_loss_ms 自下放开始计，到首次双瓣接触数不足的物理步末，空值表示未失持。
- `physics.npz` 的 rows 依次为接触钳瓣数、刚体接触计数、最低点、节点均值 XYZ、重叠量、台面和任意支撑标志、最小和最大钳瓣角、两瓣法向力、切向速率。位置为 mm，力为 N，速率为 mm/s。controls 为规划控制。path.npz 保存关节路径 Q 和台架变换 H。
- pairs.csv 仅列成对的物理试验。commands.csv 是四段历史的离线动作敏感性检查，无新物理落点。summary.json 按各策略相对于自身无噪声零延迟的二维动作差汇总。
- `replay.html` 在支持 WebGL 的浏览器本地打开。失败工况仅在诊断模式展示，仍要求几何审计通过。5 ms 的画面可能略过短暂失持，以物理步记录为准。
- `receiver.py` 检查活动工具和弧形件场景中的执行器。接收钳的 CAD、安装、TCP、驱动和实物参数仍待确认。未使用旧平行夹爪、焊接或隐藏附着。该台架未验证真实纱布材料或双钳交接。
