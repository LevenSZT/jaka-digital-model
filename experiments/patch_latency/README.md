# 第 23 阶段 · 带时间戳的下放反馈

在已有 C7 左臂柔性片台架上复核第 22 阶段的双轴反馈。保持同一目标、几何、动作周期、摩擦参数分组和验收条件。右侧电钩停驻。限离线仿真，无实机通信。

## 如何复现

在原仓库根目录用 PowerShell，准备好原模型、Python 虚拟环境和第 22 阶段保留完整 manifest.json 的本地输出目录。上阶段的分享 ZIP 可能没有全部清单文件。命令中的 previous_dir 表示原始目录。

```powershell
$py=".\.venv\Scripts\python.exe"
$env:OPENBLAS_NUM_THREADS="1"
$env:PYTHONUTF8="1"
& $py -m pytest -s -q -p no:cacheprovider experiments
& $py experiments/patch_latency/review_latency.py outputs/latency23 previous_dir
& $py experiments/patch_latency/review_latency.py outputs/latency23 previous_dir --verify
```

首条计算命令要求新目录。--verify 复核完整物理记录并重新生成报告数据、图表和回放，不重跑动力学。只测单个延迟对照无需上阶段记录，例如 10 ms 的中心工况

```powershell
& $py experiments/patch_latency/latency.py outputs/example23 1
```

并行运行请按不同索引分进程，每个索引只运行一次。同一进程内可复用下放前的物理检查点。完整矩阵还需要用 experiments/patch_adaptive/adaptive.py 分别运行 6、7、9、10 四个案例的 vector 模式。输出均存放在单独的本地实验目录。

## 实验设计

- 零延迟补测 9×9、25 μs、7×7、100 μs、9×9、100 μs 下 μ=0.85、0.90。其余零延迟候选和原轨迹引用第 22 阶段结果。两组参数未改动，11 组对照均按实际关节与物理记录复验。
- 新增 13 对延迟仿真。中心工况为 9×9、100 μs、μ=0.80、起点 X +1.1 mm。无噪声时分别测试 5、10、15、18、20 ms。另在 10 ms 改用 +0.9 和 +1.3 mm 起点、50 μs 时间步、μ=0.85 或 0.90，每次改变一个因素。中心工况在 10 ms 下另试 2301–2303 三个噪声种子。
- 数据相对下放开始计时。stale 在时刻 0 用截至 −L ms 的观测。aligned 先按原轨迹下放，在第一个不早于 L 的 5 ms 规划时刻使用截至 0 的数据。18 ms 延迟向上取到 20 ms，刻意使用带时标的指定包，因此应与 20 ms 对齐动作相同。这两项不能当作独立重复测量。
- 调用链为 latency.simulate → grip.execute → study.trial → latency.decide → adaptive.action → grip.trajectory。两个实验接口增加可选等待时间和观测年龄。物理检查点仍位于下放边界，回调前已经执行的额外步也要逐值匹配。修正从指定 tick 之后才生效，五次插值压缩到剩余的 180−wait ms，初始点、目标和开钳时刻不动。求解和通信计算开销未建模。
- 控制器仅看 40 ms 可用历史的最后 10 ms。噪声为平面两轴各 0.1 mm、切向速率 0.15 mm/s 标准差的独立高斯扰动，速率裁剪到非负。采用相同种子按窗口内样本序号配对，非实测传感器分布。不以网格、摩擦或末态真值调节控制器。没有瞬移、附着、焊接或切换为旧平行夹爪。
- 验证器核对原始清单、轨迹和控制序列、几何检查、末态位置、接触事件。重建每次允许读取的观测窗口和噪声，确认命令可复现。对齐无噪声时要求命令与该条件零延迟相同。零修正要求全过程记录与原轨迹一致。
- 通过要求原物理判据、采样几何审计、平面末态节点均值到 (21,−32) mm 的误差 ≤5 mm。另列完整双瓣保持和最终连续 100 ms 静置，不改变原验收。全部样本都是离散测试，不能外推实机、材料标定或任意延迟。

## 输出

controls.csv 汇总补齐后的无延迟对照，runs.csv 记录延迟试验，pairs.csv 每行比较同一参数的两种处理，gain_mm 为直接使用旧观测的误差减对齐误差。summary.json 单列本阶段计算量。delay.png 和 variants.png 为实验图，replay.html 为含本地几何的十组 WebGL 回放。分享前请确认模型授权。

回放每两项组成一对。用“下放起点”跳到最后一帧横移，再用“对齐修正时刻”定位到对齐组开始施加修正之前的最后一帧。“切换配对策略”保留当前时刻和镜头。中心间距比较同一帧的平面位置，末态误差比较各自到同一目标的距离。回放每帧 5 ms，精细接触事件请使用对应目录的 physics.npz。
