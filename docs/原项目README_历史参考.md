# Pico Teleop

## Wrist control and tabletop training

**Paused pending real gripper reconstruction:** the former parallel-jaw proxy
does not represent this instrument and the training entrypoint is disabled.
Use `python scripts/desktop_twin.py` to inspect the original instrument.
See [the gripper mechanism audit](docs/gripper_mechanism_audit.md).
The following describes the archived prototype, not validated device behavior.

Run `python scripts/training_twin.py` and open `http://127.0.0.1:8081/` for
the new rigid-body ring task. It uses MuJoCo, a simulated parallel-jaw proxy,
and real contact/friction (no ring attachment). Desktop wrist/trigger controls
and Pico relative quaternion commands share the instrument controller.
See [the training guide](docs/tabletop_training.md) for setup, Pico HTTPS access,
control conventions, verification, and prototype limitations.

## Desktop-only twin (no Pico required)

```bash
python scripts/desktop_twin.py
```

Open `http://127.0.0.1:8080/` on the PC. This entrypoint loads all three arms
and the left instrument with its 64 mm mount, and serves the desktop page
without a headset, WebXR session, or TLS certificate. Drag to orbit and scroll
to zoom. `Start Demo` animates the two operating arms for 30 seconds;
`Start Record` records the canvas; `Stop` stops demo/recording. Instrument
articulation stays at its configured zero pose. Use `--port 8081` if needed.
Open `http://127.0.0.1:8080/?demo=1` for automatic demo playback.

Minimal Python-side receiver for Pico controller communication checks.

## Packet Format

The UDP receiver expects UTF-8 JSON objects:

```json
{
  "type": "pose",
  "device_id": "pico-headset-01",
  "timestamp": 123.456,
  "seq": 1,
  "left": {
    "valid": true,
    "position": [0.0, 0.0, 0.0],
    "rotation": [0.0, 0.0, 0.0, 1.0],
    "trigger": 0.0,
    "grip": 0.0,
    "primary_button": false,
    "secondary_button": false,
    "menu_button": false,
    "joystick": [0.0, 0.0]
  },
  "right": {
    "valid": true,
    "position": [0.0, 0.0, 0.0],
    "rotation": [0.0, 0.0, 0.0, 1.0]
  }
}
```

Quaternion order is `x, y, z, w`.

The Pico-side app should send:

- `type="hello"` once when the app starts.
- `type="pose"` continuously while tracking is active.
- Monotonic `seq` values so packet drops can be detected.

See `examples/PicoUdpPoseSender.cs` for a Unity-side sender script.

## Monitor Effective Headset Connection

```bash
python scripts/connection_status.py --host 0.0.0.0 --port 5005
```

This reports whether a Pico-side sender is currently connected, the sender
address, packet age, estimated pose rate, and sequence drops.

## Print Live Controller Parameters

```bash
python scripts/print_pose.py --host 0.0.0.0 --port 5005
```

## Record Raw Packets

```bash
python scripts/record_raw.py --host 0.0.0.0 --port 5005 --output runs/pico_raw.jsonl
```

## Local Smoke Test Without Pico

In one terminal:

```bash
python scripts/print_pose.py --host 127.0.0.1 --port 5005
```

In another terminal:

```bash
python scripts/send_dummy_packet.py --host 127.0.0.1 --port 5005 --count 100
```

This first version only verifies Pico-to-PC communication and controller
parameter parsing. Coordinate transforms, incremental mapping, LeRobot
integration, and safety limits should be added after the raw stream is stable.

## WebXR Prototype

WebXR lets the Pico browser read headset/controller poses and send them to the
PC over WebSocket. It is useful for quick validation before building a native
APK.

Generate a local TLS certificate:

```bash
bash scripts/generate_webxr_cert.sh PC_LAN_IP
```

Replace `PC_LAN_IP` with the actual LAN address of this PC, for example
`192.168.1.23`. Do not pass the literal text `PC_LAN_IP`.

Start the PC server:

```bash
python scripts/webxr_server.py --host 0.0.0.0 --port 8443
```

For the current JAKA simulation visualization, pass the migrated config and
optional joint snapshot:

```bash
python scripts/webxr_server.py \
  --host 0.0.0.0 \
  --port 8443 \
  --sim-config configs/jaka_multi_arm.yaml \
  --joint-state Jaka-sim/dual_robot_joint_state.yaml
```

Open the page from the Pico browser using the PC LAN IP:

```text
https://PC_LAN_IP:8443
```

If the browser warns about a self-signed certificate, accept the warning for
local testing. For long-term use, install a trusted local CA certificate on the
headset or serve the page through a trusted HTTPS endpoint.

The page shows a local privacy notice. It does not request camera, microphone,
or file permissions. It only sends WebXR headset/controller pose and controller
input states to the same PC server after the user checks the consent box and
presses `Enter VR`.

The privacy gate is implemented in `webxr/index.html`: no WebSocket connection,
WebXR session request, or pose transmission happens until the consent checkbox
is enabled and the user presses the connection buttons.

The WebXR view renders a simulation scene:

- floor grid and world axes
- JAKA support frame and abdomen ellipsoid from `configs/jaka_multi_arm.yaml`
- left/right JAKA joint chains, TCP cross markers, and shaft lines
- official JAKA Zu3 STL mesh surfaces when using
  `configs/jaka_multi_arm_official.yaml`
- left/right WebXR controller axes

Rendering places the virtual viewer at cell coordinates
`[x=1.15, y=0.0, z=-0.82]`, centered on the left/right arm symmetry line and
looking along cell `-X` toward the abdomen model. The view mapping is
`viewer = [cell_y - viewer_y, cell_z - viewer_z, cell_x - viewer_x]`. In this
view, cell `+Z` is up, cell `+Y` is the user's right, and cell `-X` is forward.
The same inverse mapping is used for controller translation deltas during the
current prototype control mode.

The initial view places the robot scene in front of the headset as if the user
is standing behind the robot side and looking toward the abdomen model.

Hand primary-button control prototype:

- Press the left controller primary button once to set the left controller as
  the relative zero pose and control the left arm target.
- Press the right controller A/primary button once to set the right controller
  as the relative zero pose and control the right arm target.
- Pressing the right controller A/primary button also freezes runtime RCM
  points for all three enabled arms. Each point is computed in world coordinates
  as `current_arm_end + current_shaft_direction * 0.4 m`, using
  `configs/rcm_constraints.yaml`.
- Each controller translation delta moves its corresponding virtual TCP target.
- Targets follow controller translation directly and are not clamped to the
  abdomen ellipsoid in the current prototype.
- A shaft line is drawn from each configured RCM point to its active target.
- Press the same primary button again to stop that hand's control overlay.

The browser sends each active TCP target to the PC server as `sim_control`.
With `configs/jaka_multi_arm_official.yaml`, the PC server runs FK and numerical
IK on the official JAKA Zu3 URDF chain and returns `sim_state_update` with
updated joint values and link mesh transforms. Older configs still use the
migrated JAKA DH model.

Current IK scope:

- position-only TCP IK
- optional RCM residual term from configured or runtime-frozen RCM point
- finite-difference Jacobian
- no orientation IK yet
- no real robot command output

The configured RCM values are placeholders until runtime calibration. In the
current WebXR prototype, pressing right A freezes runtime RCM points for
`left`, `right`, and `assistant`; those runtime points override the placeholder
YAML values until the server restarts or A is pressed again.

The official scene also enables an assistant arm using the official
`jaka_minicobo.urdf`. It is mounted on the rectangular support frame's top
plane and carries a parametric binocular endoscope, 542 mm from flange to
camera plane including a 90 mm adapter, with a 10 mm shaft and 12 mm stereo
baseline. A provisional widened head accommodates the two lenses. The right
arm carries a 517 mm hook electrocautery assembly with a 5.2 mm shaft and
25 + 40 mm adapter stages. See `outputs/solid_tools/README.md` for confirmed
dimensions versus provisional geometry and TCP definitions. These are geometric
models; camera imaging, physical contacts, and electrosurgical effects are not simulated.

The minicobo base plane is parallel to the ground on the support frame top
surface, yawed toward the abdomen, and its initial posture is bent forward so
the endoscope points at the midpoint of the initial left/right instrument tips before runtime control begins.

Recommended official WebXR twin startup:

The official configuration now attaches `grip_urdf/urdf/夹爪器械.urdf` to
the left Zu3 flange with a confirmed +Z translation of 0.064 m. Installation
yaw is provisionally zero. Five instrument joints remain at their configured
zero positions, independently of the six arm joints. The instrument TCP is a
provisional point on `link_pitch_5`; it drives both rendering and position IK.
See `outputs/grip_validation/README.md` for validation, assembly preview,
calibration limits, and configuration details. Restart an existing server to
load the updated configuration.

```bash
python scripts/webxr_server.py \
  --host 0.0.0.0 \
  --port 8443 \
  --sim-config configs/jaka_multi_arm_official.yaml \
  --joint-state Jaka-sim/dual_robot_joint_state.yaml \
  --rcm-config configs/rcm_constraints.yaml
```

The server exposes official mesh assets under
`/assets/jaka_description/meshes/jaka_zu3_meshes/*.STL`, backed by
`external/jaka_ros2_zu3/src/jaka_description`.

## JAKA Simulation Migration

Reusable kinematics and validation logic from `Jaka-sim` has been migrated into
`pico_teleop.sim`.

Run a smoke check:

```bash
python scripts/check_jaka_sim.py --config configs/jaka_multi_arm.yaml
```

Run it with the old live joint-state snapshot:

```bash
python scripts/check_jaka_sim.py \
  --config configs/jaka_multi_arm.yaml \
  --joint-state Jaka-sim/dual_robot_joint_state.yaml
```

The new loader normalizes old millimeter-based JAKA config values to meters.
The old `robot_111`/`robot_112` mapping is explicit in
`configs/jaka_multi_arm.yaml`; do not infer left/right arms by sorting robot ids.

### 内窥镜视野切换

桌面孪生顶部点击「内窥镜视野 (E)」，或在非输入框区域按 **E**，进入镜头视野；再次点击/按 E 返回原外部视角。「Reset View」也会退出镜头视野。镜头位置、前向和上方向随 mini 当前姿态更新，镜头模式禁用鼠标环绕与缩放，隐藏调试线框。当前是双目中心的单幅虚拟视野，纵向 FOV 70° 为显示参数，不是实测光学标定或左右眼立体输出。

mini 初始镜头朝向两器械尖端中点，工作距离约 255 mm；原位只修改 mini 关节初值，不移动底座。初始姿态的三角网格检查结果见 `outputs/endoscope_home/clearance.json`，mini/内窥镜与左右臂及器械最小间距约 119 mm；检查不覆盖后续运动、组织或支架接触。复核脚本 `scripts/check_endoscope_home.py` 需分析依赖 trimesh、python-fcl（运行孪生不需要）。
