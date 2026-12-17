# 单 UFO 行走与视频联合控制

实验分支 `codex/ufo-unified-video`。在配置好 Teacher 和 C_full4 的 RoboJuDo 根目录运行。先做 MuJoCo 复测。当前尚无 4060、实体手柄或真机验证，S4 的控制 P99 有超过 20 ms 的记录。

## 1. 同步并启动仿真

```bash
git fetch origin
git switch codex/ufo-unified-video
git pull --ff-only origin codex/ufo-unified-video

.venv/bin/python scripts/run_ufo_camera_demo.py \
  --ufo-only --control-input keyboard --mouse-hands \
  --camera-backend k4a --camera 0 --vision-profile low-latency
```

- 已装原版部署环境可直接复用。默认运控使用 `.local/ufo_c_full4/` 和 `.local/rgb_bfm/original_pipeline/models/ufo_g1/backward_encoder.onnx`。不需要 AMO、新的 192M 权重或 H。用普通摄像头时换成 `--camera-backend opencv`。
- 桌面标准 USB 手柄改用 `--control-input joystick --mouse-hands`。需要键鼠或 USB 时保持 **UFO edit controls** 窗口聚焦。只用 G1 遥控时可省略鼠标窗口。
- 预览和录制沿用 `--display_ref --record`。原始参考窗显示视频人物的动作，观察手脚编辑效果请看受控机器人。原有 `--teacher-joint`、`--teacher-angular`、`--teacher-valid-dt`、`--yaw-blend` 和 `--trace-dir` 可继续用。
- 日志仍在 `.local/camera_demo/run_*/` 与 `.local/workstation_runs/run_*/` 下。查看 `control_metrics.json` 的 `control_timing`、`samples[].z_source`、`edit`、`h_valid` 和 `dual_policy.events`。保留原日志字段名，只有一个 UFO 模型。

## 2. 操作与检查

松开按键、摇杆回中。按 A 进入预备姿态，等约 3 秒。按 Y 后保持静止约 1 秒，出现 WALK 再回中半秒。按 B 重置视频并等待 TRACKING。Y 或 X 退回行走。R2 或空格请求停止，停止后先松开，再按 A、Y 重新准备。锁定的故障需检查日志后重启。

| 检查 | 操作和预期 |
|---|---|
| 行走 | 方向键或左摇杆控制平移，J / L 或右摇杆转向。松开后回到零速参考。 |
| 边模仿边移动 | 人物持续挥手，按 B 后用方向键或左摇杆叠加移动。保持手臂原动作。 |
| 同时调掌位 | 保持移动，按住鼠标左键或右键拖动对应手掌，滚轮调前后。也可按住 1 / 2 后用 I/K、U/O、W/S。只控制掌心三维偏移，不含手指。 |
| G1 手柄 | 按住 L1 / R1 选掌，右摇杆左右和上下调横向与高度，十字键上下调前后。松开肩键后右摇杆要回中。 |
| 撤销和中断 | Backspace 或十字键左清除修正。Y/X、视觉超时、丢人或检测保持帧均撤销编辑并回到 UFO 行走。恢复视频需重新按 B。检查丢帧、漂移、脚滑、停止和回退。 |

完整按键和限幅见[输入说明](edit_inputs.md)。所有模式切换只改变 z 的来源及其目标航向，切换时约 0.5 秒平滑过渡。启动预备和静止校准使用固定姿态，故障和停止沿用保护保持。稳定运行时只有一个 C_full4、一个 Actor 和一份实测动作历史。视频编辑在 B 之前进行，按当前姿态调整身体点速度和双臂参考，不叠加关节动作残差。不启用 H 且无编辑、过渡结束时直接使用 Teacher 原始 z。

## 3. 可选的 H 位置反馈

默认左摇杆叠加速度，松杆后速度修正平滑回零。要把移动累积成位置偏移，先完成[固定相机标定与 token.npz 放置](../experiment.md)和[H 资源准备](task_control.md)。标定文件类型应为 `rgb-bfm-hmr2-xy-v1`。在本分支根目录保留原 `.venv`，只为 H 子进程运行一次 `.venv/bin/python scripts/setup_ufo_tasks.py`。将下面两个参数一起追加到启动命令。

```text
--xy-config .local/xy/camera.json --h-release ../rj-tasks/assets/g1_h
```

H 使用独立的 MuJoCo 3.8.1，不需要升级原控制环境的 3.4.0。每次进入视频时对齐人体与机器人起点，额外位移目标限制在 1 米内，松杆保留，清除后重新对齐。只有 `--xy-config` 时只更新参考位置。未检测到有效 token 校正时 H 模式不会进入跟踪。跟踪中校正失效、H 明确故障或 H 连续无效超过 5 拍会回到行走。估计进程或本体传感器异常会触发保护停止。

## 4. G1 工作站入口

仅在完成目标电脑的仿真、延迟、输入和安全检查后考虑实机。先按[部署说明](deployment.md)准备独立保护与机载控制切换。沿用 `UFO_REAL_ROBOT_OK=1` 授权检查，下面的示例不自动授权。命令中的网口名需对应当前工作站。

```bash
.venv/bin/python scripts/run_ufo_workstation_real.py \
  --net-if enp3s0 --ufo-only --control-input unitree --mouse-hands \
  --camera-backend k4a --camera 0 --vision-profile low-latency
```

G1 模式直接读取同一 DDS 反馈帧中的遥控按键和轴。选 `keyboard` 或 `joystick` 可用电脑辅助移动和控手，真机预备和模式切换仍用 G1 的 A/Y/B/X，保留物理 R2。R2 为软件停止请求，不能代替独立急停。准备和标定时需外部支撑保持静止直立。当前不支持仅提供 z 的 TCN/GRU 模式下编辑手臂。

## 回退

退出程序后重新运行[原始实验命令](../experiment.md)即可对照。去掉 `--ufo-only`、`--control-input`、`--mouse-hands` 和 `--h-release`，改用 `--policy-version c-full4 --variant teacher --with-amo`。两条旧实验分支都保留。
