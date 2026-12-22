# Change Log

This log records concise implementation changes. Keep entries short: intent,
files touched, verification, and next step. Do not paste long terminal output.

## 2026-06-02

- Scope: started migration of reusable Jaka-sim logic into the current Pico WebXR project.
- Decision: migrate kinematics/RCM/validation first; defer MuJoCo/Isaac integration until FK and frame conventions are verified.
- Source assets: `Jaka-sim/data/configs/system.yaml`, `Jaka-sim/src/kinematics`, `Jaka-sim/src/constraints`, `Jaka-sim/src/analysis`.
- Risk noted: old config uses millimeters while WebXR uses meters; migration must convert all lengths to meters internally.
- Risk noted: old live joint-state scripts may map `robot_111`/`robot_112` to left/right by sorted keys; new config must map arms explicitly.
- Implementation: added `pico_teleop.sim` modules for transforms, modified DH FK, multi-arm state computation, RCM residuals, approximate validation, and explicit robot-id joint-state loading.
- Config: added `configs/jaka_multi_arm.yaml`; left/right arms enabled, third `assistant` arm is a disabled placeholder pending real base extrinsic and joint snapshot.
- Verification note: unit conversion now scales DH `a/d` and geometry lengths from mm to m while preserving angle/joint-limit fields.
- Risk noted: old joint limits use simplified `[-3.14, 3.14]`; recorded left J1 is about `3.743 rad`, so real JAKA joint limits or angle wrapping must be confirmed before using joint-limit validation for safety.
- Scope: prepare first WebXR simulation visualization using migrated JAKA config parameters.
- Goal: expose current FK state from PC server and render a minimal VR scene so the headset is no longer black during WebXR pose streaming.
- Implementation: added `/sim_state` endpoint to `webxr_server.py`, backed by `pico_teleop.sim.state.build_sim_state`.
- Implementation: updated `webxr/index.html` to render a native-WebGL line scene in VR: floor grid, axes, support frame, abdomen ellipsoid, JAKA joint chains, TCP markers, shaft lines, and controller axes.
- Visualization convention: render maps JAKA/cell `z-up` to WebXR `y-up` as `[x, z, -y]`; this is only for display.
- Verification: `python -m pytest tests` passed with 6 tests; `/sim_state` returned left/right arm FK, frame, and abdomen in meters.
- Scope: add first WebXR VR-control prototype.
- Goal: place the viewer behind the robots facing the abdomen and use right-hand A as a zeroing/control latch for RCM-constrained instrument motion.
- Constraint: first version renders a constrained TCP/shaft target overlay; it does not yet solve IK or move the actual joint chain.
- Implementation: WebXR now applies scene placement for a behind-robot viewpoint, right-hand A toggles relative-zero control, controller translation delta moves a virtual TCP target, target is clamped to abdomen ellipsoid, and shaft line is drawn through configured RCM.
- Verification: Python compile and `pytest tests` passed; `/sim_state` includes RCM entries and current FK state.
- Update: control overlay now supports both hands independently; left primary button controls left arm target and right A/primary controls right arm target.
- Update: WebXR control now sends `sim_control` to the PC server; server runs lightweight finite-difference damped least-squares IK and returns `sim_state_update` so the rendered JAKA joint chains move.
- Limitation: IK is currently position-only with an RCM residual term; no orientation IK or real robot command output yet.
- Verification: added IK smoke test; `pytest tests` passed with 7 tests; WebXR server started and `/sim_state` responded with current FK state.
- External resource: `git clone` of `JAKARobotics/jaka_ros2` failed checkout on `/media/imris/Lenovo` because repository image filenames contain `:`; cloned Git objects are usable but worktree is incomplete.
- Workaround: extracted only `src/jaka_description` and `src/jaka_zu3_moveit_config` from the Git archive into `external/jaka_ros2_zu3`, avoiding invalid `images/` filenames.
- Official Zu3 assets found: `jaka_description/urdf/jaka_zu3.urdf`, `jaka_description/meshes/jaka_zu3_meshes/Link_0.STL` through `Link_6.STL`, and `jaka_zu3_moveit_config/config/{joint_limits.yaml,kinematics.yaml,jaka_zu3.srdf}`.
- Implementation: added lightweight URDF parser/FK utilities and scripts to extract official Zu3 metadata and compare DH FK against official URDF FK.
- Config: added `configs/jaka_multi_arm_official.yaml` with official Zu3 joint limits, velocity limits, asset pointers, and DH lengths adjusted from URDF origins.
- Finding: official URDF joint limits allow recorded left J1 `3.743 rad`; prior `[-pi, pi]` limits were invalid for Zu3.
- Finding: adjusted DH FK matches official URDF Link_6 pose within about 2 mm for recorded snapshots, with near-zero rotation delta. Use the official URDF chain directly for exact FK/collision.
- Verification: `pytest tests` passed with 9 tests; official summary written to `configs/jaka_zu3_official_summary.json`.
- Scope: make official Zu3 URDF/mesh the effective WebXR twin path.
- Implementation: WebXR server now detects `official_assets.urdf`, caches the official URDF model, serves JAKA description STL assets, uses official URDF FK for state, and uses official URDF position IK for hand-control updates.
- Implementation: WebXR rendering now asynchronously loads official STL meshes and draws solid robot link surfaces while preserving the existing debug line overlay.
- Limitation: official mode is still position-only IK; orientation IK, calibrated RCM constraints, collision checking, and real robot command output remain next-stage safety work.
- Update: changed the WebXR scene placement to a robot-behind viewpoint: cell `+Z` maps to headset up, cell `+Y` maps to user right, and cell `-X` maps forward toward the abdomen; controller translation deltas now use the inverse of that mapping.
- Update: clarified the default viewer as an explicit symmetric cell-world point `[x=1.15, y=0.0, z=-0.82]`, behind both arms at equal left/right distance and looking toward the abdomen along cell `-X`.
- Scope: add center upper assistant robot and remove abdomen-surface target clamp.
- Implementation: official config now enables an assistant `jaka_minicobo` arm above the support-frame centerline with its own official URDF, mesh set, joint limits, and a 0.5 m binocular endoscope tool.
- Implementation: official URDF state/IK now support per-arm URDF models and per-arm tool/joint-limit overrides; WebXR renders the endoscope shaft and two camera endpoints.
- Control update: controller targets now follow hand translation directly instead of being projected back onto the abdomen ellipsoid.
- Scope: add runtime RCM calibration from Pico A button.
- Config: added `configs/rcm_constraints.yaml` with `offset_from_arm_end_m: 0.4`, enabled arms `[left, right, assistant]`, and RCM IK weight.
- Implementation: right-hand A/primary now sends `sim_set_rcm_from_current`; the server freezes one world-frame RCM point per enabled arm as `current_arm_end + current_shaft_direction * 0.4 m`.
- Implementation: official URDF IK now includes the RCM residual term, and WebXR renders calibrated runtime RCM points in magenta.
- Config: adjusted assistant `jaka_minicobo` home posture to bend forward with the 0.5 m endoscope pointing toward the abdomen model.
- Correction: minicobo is now horizontally mounted on the rectangular support frame top plane with base plane parallel to ground and yawed toward the abdomen.
- Correction: runtime RCM is computed from the robot arm end/flange, not from the distal instrument tip.
