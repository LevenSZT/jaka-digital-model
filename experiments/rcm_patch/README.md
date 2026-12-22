# C7 / R7 整臂路径与柔性片接触实验

在项目根目录使用 PowerShell。输出目录须为新目录，脚本拒绝覆盖已有实验。仅作离线仿真。实验包不连接硬件，不改变默认网页、规划快照和机器人配置。仿真参数未经实测。

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:OPENBLAS_NUM_THREADS = "1"
$env:PYTHONUTF8 = "1"
$exp = "experiments/rcm_patch"
$folder = "outputs/patch_" + (Get-Date -Format yyyyMMdd_HHmmss)
& $py -B "$exp/experiment.py" C7 "$folder/c20"
& $py -B "$exp/experiment.py" R7 "$folder/r20"
& $py -B "$exp/experiment.py" C7 "$folder/c81" --z -2 --raise-on-open --lower-steps 36
& $py -B "$exp/experiment.py" R7 "$folder/r81" --z -2 --raise-on-open --lower-steps 36
& $py -B "$exp/verify.py" "$folder/c20" "$folder/r20" "$folder/c81" "$folder/r81"
& $py -B "$exp/render.py" "$folder" replay.html c81 r81
& $py -B "$exp/experiment.py" C7 "$folder/half81" --z -2 --raise-on-open --lower-steps 36 --dt .00005
& $py -B "$exp/experiment.py" C7 "$folder/mu81" --z -2 --raise-on-open --lower-steps 36 --mu .85
& $py -B "$exp/metrics.py" "$folder"
& $py -B "$exp/plot.py" "$folder"
& $py -B -m pytest -q -s -p no:cacheprovider "$exp"
```

- 依赖项目开发、物理和分析环境。每次运行先创建全新的目录。默认输出 result.json、frames.json、path.npz 和 audit.json。物理或几何不通过时返回非零。高摩擦为已知失败对照。若路径求解、数值或碰撞检查中断，须查看异常，不得把缺失的结果当作通过。
- `experiment.py` 复用双臂方案库、Chain、PortStudy、CAD 铰链模型及 motion_steps。左臂 6 轴和器械 5 轴联合拟合，右臂 6 轴保持。姿态和位置每 5 ms 由 FK 给出。两节点间的物理驱动采用位置线性插值和旋转球面插值。每次只驱动腕部和钳瓣，无固定柔性节点。物理仿真与整臂几何复核分开执行。
- `fixture.py` 从台架构建逻辑派生。rail 是半间距，单位 mm。固定 18 mm 边长和 0.144 g 总质量。n=9 仅用于敏感性试验。默认网页回放只为 7×7、11 mm 支轨间距的四个指定案例制作，回放使用本机 Edge 或 Chrome 打开，不用启动服务器。
- `verify.py` 比较 URDF 和物理引擎两钳瓣铰链原点，按 mj_step 的几何输出时刻对齐。该对比只检查模型间一致性。几何审计使用每 5 ms 的关节状态，对相邻变化超过 0.5° 的关节段加密。无法替代连续碰撞检测、整机力矩仿真或实测。
- `metrics.py` 追踪保持末帧靠近钳瓣局部 [19,0,0] mm 的同一节点，并计算相对铰链的位移。夹取区间腕部姿态保持。节点移动含形变，不能直接等同于界面滑移。
- `result.json` 的 args 依次为方案、横移 X、横移 Y、下放终点 Z、时间步、闭合指令、摩擦、支轨半间距、杨氏模量、开钳方式、横移帧数、进给偏移、节点边长数、下放帧数。早期筛选目录只保存显式参数，未传值用 trial 默认值，c10、c11、r10 使用旧台架 7.5 mm 半间距。开钳方式 0 原位，1 回升至零，2 把部分横移留到下放。

