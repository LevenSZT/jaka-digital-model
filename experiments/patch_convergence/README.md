# 第 21 阶段 · 固定控制策略的网格与时间步复核

在独立实验目录复用 `patch_grip.grip.run`、`patch_stability.study.trial`、`rcm_patch.fixture.build`、原几何审计、物理验收和 WebGL 回放。右侧电钩停驻，只操作左侧 CAD 钳瓣。运行仅用于本地仿真。

## 运行与复查

需要项目模型和虚拟环境。从仓库根目录打开 PowerShell。全量运行会创建新目录，若目录已存在则停止。

```powershell
$env:PYTHONUTF8="1"
$env:OPENBLAS_NUM_THREADS="1"
$py=".\.venv\Scripts\python.exe"
& $py -m pytest -q -s -p no:cacheprovider experiments
& $py experiments/patch_convergence/convergence.py outputs/convergence21
& $py experiments/patch_convergence/convergence.py outputs/convergence21 --verify
```

`--verify` 要求 19 份完整记录，重算 CSV、JSON、图表和 HTML，不重跑物理仿真。可加 `--previous <上一阶段原始目录>` 复核 manifest.json 内的文件哈希，并逐值对照 9×9 的两条历史轨迹。该选项需要保留清单所列的全部文件。无需历史数据也可独立执行。

也可以在独立目录分批执行第 20 阶段入口，示例如下。每次调用生成一条新记录。使用独立进程并行计算时请给各工况保留唯一名称，避免同进程线程共享工作目录。矩阵定义见 `convergence.py::matrix`。

```powershell
& $py experiments/patch_grip/grip.py outputs/example C7 25 .85 1.1 11 .418 180 --z 8 --transfer 4 4
& $py experiments/patch_grip/grip.py outputs/example C7 100 .85 1.1 9 .418 180 --z 8 --transfer 4 4 --depth .25
```

## 控制变量与指标

- 固定 C7、闭合指令 0.418 rad、下放 180 ms、高度参数 +8 mm、搬运偏置 (+4, +4) mm、开钳指令 (−1, −6.95) mm、目标 (21, −32) mm。5 ms 规划周期。柔性片 18×18 mm、总质量 0.144 g，接触半径 0.4 mm。保留既有材料模型、支撑和碰撞。物理时间步仅影响仿真积分及接触求解，不改变指令周期。
- 网格对照共 9 组。节点数 7×7、9×9、11×11 分别对应材料间距 3、2.25、1.8 mm。每个网格测试 100、50、25 μs。固定薄片摩擦参数 0.85 和起点 +1.1 mm。验证实际编译的网格、总质量、材料坐标、三角形连接及步长，逐值核对关节、控制、台架变换与阶段标记。
- 9×9 与 100 μs 下，起点 +1.0、+1.1、+1.2 mm 与摩擦参数 0.80、0.85、0.90 交叉。两矩阵共享一组。起点变化会同时平移薄片和抓取轨迹。额外两组只将抓取轨迹相对薄片偏移 ±0.25 mm，用来区分抓取位置误差与共同平移。
- 依据各试验 `params`、`transfer_bias_mm`、`command_mm` 与实际路径复核。旧工具的 `case` 和 `args` 是默认模板值，未完整描述覆盖后的动作。
- `runs.csv` 的 qualified 沿用原物理验收、几何采样审计和末态节点平均 XY 误差 ≤5 mm。另列 uninterrupted（从提起首步至开钳前，双瓣接触始终有效）、stable（最后 100 ms 持续落台且脱钳，三个方向的中心极差均小于 0.2 mm）、revoked（静置撤销次数）。这些观察项不覆盖原验收结论。失持即使只有一个物理步也会被记录。首次双瓣均脱离不保证其后不会复触。
- `differences.csv` 将时间步减半和网格加密分开比较。endpoint_xy_mm 是两个最终落点之距，error_delta_mm 是两者到目标的距离之差，二者可能相差很大。按实际材料三角形线性插值到同一 21×21 参数网格，计算各阶段末对应点三维距离的均方根。centered 指移除平均平移，仍包含转动。没有把这套采样点替换为验收中心。
- `events.csv` 标记保持、提起、横移、下放、松开结束、静置结束以及首次脱钳与触台。以开钳起始为零，物理步末为时标。速度取之前 2 ms 的平均位移速率。first_plate 自下放起搜索。不同工况的首次事件可能不同步。`spread.csv` 在共同 5 ms 帧上独立比较三种网格的薄片中心。
- `matrix.png`、`resolution.png`、`timing.png` 和 `replay.html` 用于展示。回放包含九组网格与步长试验。仅在几何审计通过时允许诊断回放。回放内含本地模型，分享前核对授权。
- 单次确定性试验无法估计任务成功概率。通过 5 mm 判据不等于数值收敛。网格改变离散接触和弹性响应，尚未实测标定真实纱布。不得外推到实机或双钳交接。

## 落点分散程度

`summary.json` 中的 endpoint_disks 对已记录的平面落点枚举两点直径圆和三点外接圆，取能包住所有落点的最小半径。可据此区分共同偏移与落点本身分散。若半径大于 5 mm，即使把这些已记录落点做同一平移，也不能使它们全部落入验收圈。该几何量不预测控制器改变后的接触响应。试验中没有移动目标或改变补偿量。回放显示相对于目标的最终 ΔX、ΔY。
