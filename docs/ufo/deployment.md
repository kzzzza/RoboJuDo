# UFO 测试命令

C_full 对应命令参数 `c-full4`。以下统一使用 k4a 0；真机网卡为 `enp8s0`。

真机命令保持不变，仍需 `UFO_REAL_ROBOT_OK=1`。启动不再运行独立只读预检、P99 准入或重复视觉运行检查，也不读取/生成 `real_readiness.json`；模型正常加载、A→Y→B 标定、运行时反馈与回退检查保留。

以下所有**仿真命令**均可追加 `--record`，保存上半部 RGB、下半部机器人执行画面的 MP4（960×1080，25 FPS）。窗口仍正常显示；正常退出后完成视频封装。

录像位于仓库根目录 `output/record/<控制模型>_<视觉模型>/<时间戳>/record.mp4`，例如 `output/record/c_full_tcn_gru/2026_1124_1222/record.mp4`。同一分钟重复运行自动添加 `_01` 等序号；每次目录还保存 `recording.json` 和逐帧时间戳。上下画面按实际时间录制，保留跟随延迟。此参数不用于真机命令。

实时 TCN/TCN-GRU 默认容忍连续 9 帧人物漏检，期间复用最后有效 z（TCN-GRU 同时复用根姿态）；第 10 帧才报告人物丢失并触发原有回退/停止。检测恢复立即清零计数。计数按实际执行检测的帧计算，不按 50 Hz 控制循环计数。无需新增参数；可加 `--show-detection-box` 观察检测框。

## 手动 yaw 补偿

V8、C_full4 默认支持手动补偿，无需额外启动参数。M0 没有显式 yaw 输入，不使用此功能。
网络航向误差为 `error = command_yaw - estimated_yaw - fix_yaw`；只改变误差特征，
`sin(command_yaw)`、`cos(command_yaw)`、视觉参考和 AHRS 状态本身保持原值。

| 操作环境 | 减少 fix_yaw 5° | 增加 fix_yaw 5° |
|---|---|---|
| 电脑仿真 | 按 `[` | 按 `]` |
| 真机遥控器 | 右摇杆向左拨 | 右摇杆向右拨 |

只在 TRACKING 接受调整。键盘每次按下生效一次，长按不连续累加；
右摇杆先回中（绝对值 ≤0.2），拨动超过或达到 0.5 后调整一次，再次回中才能继续。
因此持续推住摇杆不会不断累加补偿。AMO 下保留原来的行走/转向控制。
Y/X 回退、R2 停止优先于补偿；其他状态的操作不会排队留到 TRACKING 执行。

`fix_yaw` 初始为 0，重新 B 标定成功或策略 reset 后归零。
例如目标 yaw=0°、估计 yaw=+10°，要消除这项偏差，需要 fix_yaw=-10°（按两次 `[`），
此时 error=0°。这个符号约定很重要：增加 fix_yaw 会减小航向误差。

仿真状态栏显示当前补偿角度。日志中的 `fix_yaw_rad` 为补偿值，
`raw_yaw_error_rad` 为补偿前误差，`yaw_error_rad` 为补偿后误差（后两者归一到 ±π）。
每次调整还记录 `manual_yaw_fix` 事件。单位为弧度，状态栏和终端提示用度。

## 公共环境

```bash
cd /home/kz/my_code/util/deploy/RoboJuDo
export PYTHONPATH=.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

## 1. C_full + TCN-GRU

### 仿真

```bash
.venv/bin/python scripts/run_ufo_camera_demo.py \
  --policy-version c-full4 --variant tcn-gru --with-amo \
  --camera-backend k4a --camera 0 \
  --vision-profile low-latency
```

### 真机

```bash
UFO_REAL_ROBOT_OK=1 .venv/bin/python scripts/run_ufo_workstation_real.py \
  --net-if enp8s0 --policy-version c-full4 --sensor-clock dds-source \
  --variant tcn-gru --with-amo \
  --camera-backend k4a --camera 0 \
  --vision-profile low-latency \
  --show-detection-box
```

## 2. m0 + TCN-GRU

### 仿真

```bash
.venv/bin/python scripts/run_ufo_camera_demo.py \
  --policy-version m0 --variant tcn-gru --with-amo \
  --camera-backend k4a --camera 0 \
  --vision-profile low-latency
```

### 真机

```bash
UFO_REAL_ROBOT_OK=1 .venv/bin/python scripts/run_ufo_workstation_real.py \
  --net-if enp8s0 --policy-version m0 --variant tcn-gru --with-amo \
  --camera-backend k4a --camera 0 \
  --vision-profile low-latency
```

## 3. m0 + TCN

### 仿真

```bash
.venv/bin/python scripts/run_ufo_camera_demo.py \
  --policy-version m0 --variant tcn --with-amo \
  --camera-backend k4a --camera 0 \
  --vision-profile low-latency
```

### 真机

```bash
UFO_REAL_ROBOT_OK=1 .venv/bin/python scripts/run_ufo_workstation_real.py \
  --net-if enp8s0 --policy-version m0 --variant tcn --with-amo \
  --camera-backend k4a --camera 0 \
  --vision-profile low-latency
```

## 4. C_full + teacher

复用上述公共环境设置。teacher 采用参考 `robojudo_ly` 的实时方式：
TCAM → 最新帧 Decoder → 原始姿态历史 → B，**不使用接触网络和 IK**。
首帧填充 50 帧初始窗口，无未来播放缓冲；视觉年龄/断流预算保持 500ms。
启动日志应显示 `Teacher realtime: Decoder -> raw state -> B; contact/IK disabled`。
操作仍为 A→Y→B，B 标定时保持静止；`--show-detection-box` 显示检测框。
详细差异见 [模型说明](models-camera.md#teacher实时-decoder--b不使用接触)。

### 仿真

```bash
.venv/bin/python scripts/run_ufo_camera_demo.py \
  --policy-version c-full4 --variant teacher --with-amo \
  --camera-backend k4a --camera 0 \
  --vision-profile low-latency --show-detection-box
```

### 真机

```bash
UFO_REAL_ROBOT_OK=1 .venv/bin/python scripts/run_ufo_workstation_real.py \
  --net-if enp8s0 --policy-version c-full4 --sensor-clock dds-source \
  --variant teacher --with-amo \
  --camera-backend k4a --camera 0 \
  --vision-profile low-latency --show-detection-box
```

V8 使用相同命令，将 `--policy-version c-full4` 改为 `--policy-version v8`。
这两种控制模型均由启动器自动要求同帧根参考。

## 5. m0 + teacher

### 仿真

```bash
.venv/bin/python scripts/run_ufo_camera_demo.py \
  --policy-version m0 --variant teacher --with-amo \
  --camera-backend k4a --camera 0 \
  --vision-profile low-latency --show-detection-box
```

### 真机

```bash
UFO_REAL_ROBOT_OK=1 .venv/bin/python scripts/run_ufo_workstation_real.py \
  --net-if enp8s0 --policy-version m0 --variant teacher --with-amo \
  --camera-backend k4a --camera 0 \
  --vision-profile low-latency --show-detection-box
```

仿真可追加 `--record`，保存到 `output/record/c_full_teacher/<时间戳>/` 或
`output/record/m0_teacher/<时间戳>/`。目前仅完成软件验证，teacher 的真人跟随质量及真机动作尚未验收。

## teacher 的 Decoder 参考动作窗口

teacher 仿真命令追加 `--display_ref`，打开 `Teacher live comparison` 实时窗口，
内容与下面的录像布局完全相同。不加 `--record` 也能观察，不生成视频；
加 `--record` 时同一张合成画面同时显示与编码。原生 sim 单视角窗口由此窗口替代，
键盘控制仍有效；原有 Camera RGB 检测框预览可用 `--no-preview` 关闭。
需要本机桌面显示；关闭比较窗口只隐藏显示，不停止控制或录制，用 Ctrl+C 退出程序。

teacher 的 A→Y→B 链路（M0 + AMO、V8、C_full4，sim/工作站 real）现在每次有效 B 按下
都会重置视觉窗口，无需新参数。请先就位，B 后保持静止直到 TRACKING。
RESETTING_VISION 期间继续 AMO，等待视觉确认清空 TCAM/姿态历史、旧检测框/复用值，
并收到重置后新采集的有效帧，再进入原有 SETTLING/标定。等待默认最多 5 秒，
超时返回 AMO，可重新按 B；Y/X 取消，R2 优先停止。长按 B 只触发一次，
TRACKING 中重新按 B 会回到 AMO 并重新初始化、标定，不沿用此前视觉会话。

真机的 `--display_ref` 仍显示单独的原始 Decoder 参考窗口（没有仿真执行面板），
可拖动/滚轮调整视角；`--record` 仍只用于仿真。

例如 C_full + teacher 仿真，同时显示参考并录制：

```bash
.venv/bin/python scripts/run_ufo_camera_demo.py \
  --policy-version c-full4 --variant teacher --with-amo \
  --camera-backend k4a --camera 0 \
  --vision-profile low-latency --show-detection-box \
  --display_ref --record
```

M0 将 `c-full4` 改为 `m0`。实时窗口和 `--record --display_ref` 的录像均为
**RGB + 四个机器人视图**（960×1620、25FPS）：

| 行 | 左侧 | 右侧 |
|---|---|---|
| 第一行 | RGB（整行） | — |
| 第二行 | Decoder 参考，跟随相机 | 仿真实际执行，跟随相机 |
| 第三行 | Decoder 参考，固定俯视相机 | 仿真实际执行，固定俯视相机 |

跟随视图没有地面网格；固定视图包含米制网格、橙色 START 初始位置与初始朝向箭头。
两个固定相机的位置和朝向不动，视场角按两边机器人位置共同扩大，保持相同比例；扩大后不自动缩回。
首次显示时对齐参考和 sim 的 yaw/水平起点；每次明确的 B 重置完成后，用新参考和当前
sim 状态更新显示基准、START 标记与固定视场角。两次 B 之间保持变换不变，保留位移和转向差异，
普通漏检/会话恢复不自动重设基准。对齐只用于显示/录像，不改变模型输入或原始参考日志。
仅 `--record` 仍是原双画面；真机原始参考窗口保持原始坐标。
录像保存路径不变，额外保存 `decoder_reference.jsonl`，包含原始姿态、关节名、帧号、时间戳和重置编号。
`recording.json` 的 `alignment_history` 保存每次显示基准；只显示时诊断信息在 `.local/video_runtime/comparison/`。
真机命令可使用 `--display_ref`，但 `--record` 仍仅用于仿真。
参考窗口状态、坐标和诊断限制见[模型说明](models-camera.md#teacher-参考动作可视化)。
