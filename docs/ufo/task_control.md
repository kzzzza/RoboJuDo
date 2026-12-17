# UFO 到点和掌心控制对比

在 RoboJuDo 仓库根目录运行。新入口只运行 G1 MuJoCo 仿真，不打开 DDS。原视频、相机和实机入口不变。

## 已装部署基线的电脑

保留原来的 `.venv` 和 `.venv-video`。从其他分支切换时先保存未提交的改动，再执行以下命令。已经在本实验分支时只需 `git pull --ff-only`。

```bash
git fetch origin
git switch codex/ufo-h-task-control
git pull --ff-only origin codex/ufo-h-task-control
.venv/bin/python scripts/setup_ufo_tasks.py
```

原控制环境使用 MuJoCo 3.4.0。G1-H-v1 动态库需要 Linux x86-64、glibc ≥ 2.29 和 MuJoCo 3.8.1。准备脚本只为本实验安装匹配当前 Python 的 MuJoCo wheel 到 `.local/ufo_tasks/<Python 标记>/mujoco-3.8.1/`，首次需要访问包源。已有兼容版本会复用。脚本可重复运行，无需重装 Torch、视觉环境或重新生成推理缓存。不要在原环境中直接升级 MuJoCo。

首次需单独取得 `roboh_assets.tar.gz`，Git 不含权重和 H。把包放在仓库的上一级目录。已解压的机器跳过解压步骤。保留 `assets/` 下的 `ufo_c_full4/`、`backward_encoder.onnx`、`ufo_192m/assets/` 和 `g1_h/`。先检查包和 H 的加载结果。

```bash
echo '5abc6dd7e9fbf9ad3f9d1e1014e11b9dc0fdff92c0c33c1877a11273070f51fb  ../roboh_assets.tar.gz' | sha256sum -c -
mkdir -p ../rj-tasks
tar -xzf ../roboh_assets.tar.gz -C ../rj-tasks
(cd ../rj-tasks/assets && sha256sum -c SHA256SUMS)
.venv/bin/python tests/test_g1_h.py --release ../rj-tasks/assets/g1_h
```

若使用新机器，请先按[部署环境](environment.md)准备控制环境。此任务无需摄像头或视觉进程。H 动态库保留构建机的搜索路径，换机后需通过上面的二进制接口测试。S4 回归使用 Python 3.10，原笔记本基线为 Python 3.11，尚未在笔记本复测。

## 实时交互

接好电脑手柄，保持摇杆回中，在有图形桌面的终端启动。一次运行一种任务。以下命令默认 H 闭环，换 `--model stable` 即可使用原底座。

```bash
.venv/bin/python scripts/run_ufo_tasks.py walk --input joystick --model 192m --asset-root ../rj-tasks/assets
.venv/bin/python scripts/run_ufo_tasks.py walk --input mouse --model 192m --asset-root ../rj-tasks/assets
.venv/bin/python scripts/run_ufo_tasks.py hand --input mouse --model 192m --asset-root ../rj-tasks/assets
```

`--input` 自动打开窗口并按时钟运行，可显式加 `--viewer`。用 `--seconds` 限制仿真时长，默认及上限均为 300 秒。**空格停止当前移动或保持掌心，Esc 退出并保存**。右键拖动旋转视角。焦点丢失或超过 200 ms 没收到新输入会取消当前指令，松键、回中后继续。手柄断开会终止本次仿真。

| 入口 | 操作 |
|---|---|
| `walk --input joystick` | 左摇杆前后、横移，右摇杆左右转向。松杆减速，按住 RB 加速，B 刹停。金色箭头表示请求速度 |
| `walk --input mouse` | 左键点击地面给出世界系目标，再点一次可改点。金色为目标，青色为真值，紫色为估计位置 |
| `walk --input keyboard` | W/S 前后、A/D 左右、Q/E 左转和右转 |
| `hand --input mouse` | 初始选左掌。1/2/3 选左掌、右掌或双掌。左键拖动平移，滚轮调深度，也支持下面的键盘操作 |
| `hand --input keyboard` | W/S 前后、A/D 左右、Q 降 E 升。1/2/3 选手，R 平滑复位 |

手部为站立掌心位置控制，默认躯干坐标系。可加 `--hands left` 或 `--hands right` 固定单手，或 `--frame world` 切到世界系。单掌限速 0.25 m/s，距起始点最多 18 cm。因初始肘部接近躯干，朝内最多移动 1 cm。出现 LIMIT 时往回移动或按 R。行走与掌心控制分开运行。

默认选择首个 GLFW 标准手柄。可用 `--joystick-id 0` 指定设备。无标准映射的摇杆需按设备轴号追加 `--joystick-axes 1 0 2`，依次为前后、横移和转向，索引从 0 起，负值为前、左和逆时针。原始轴模式只使用三个轴，刹停请按空格。该接口不读取 Unitree 真机遥控通道。

## 用同一段操作比较模型

第一次交互结束后，将命令中的 `run_FIRST` 换成实际运行目录。下例把 192M 的摇杆指令交给稳定版重新仿真。鼠标到点改为 `walk --input mouse`，手部拖动改为 `hand --input mouse`。使用同样的初始姿态、手别和坐标系。回放只读取操作者输入，机器人状态由各自的仿真与反馈重新生成。

```bash
.venv/bin/python scripts/run_ufo_tasks.py walk --input joystick --model stable --asset-root ../rj-tasks/assets --replay-input .local/camera_demo/run_FIRST
```

交互会额外写 `viewer.log` 和每控制拍一条的 `input.jsonl`。比较回放时，用下面的 `view_ufo_tasks.py` 指定第一次和重跑的目录。可用 `--clock` 给重跑也启用时钟。时延仅在运行条件一致时对比。

`summary.json` 的 `wall_hz` 是窗口交互期间实测的控制频率。S4 软件渲染测试约 36–45 Hz，未达到 50 Hz。真实手柄和 4060 尚未验证。自由行走看 `displacement_cm` 和轨迹。`walk_metric=waypoint` 时才按末秒到点误差评分。

## 预设目标比较

```bash
.venv/bin/python scripts/run_ufo_tasks.py walk --asset-root ../rj-tasks/assets --model stable --feedback h --target 1 0
.venv/bin/python scripts/run_ufo_tasks.py walk --asset-root ../rj-tasks/assets --model 192m --feedback h --target 1 0
.venv/bin/python scripts/run_ufo_tasks.py hand --asset-root ../rj-tasks/assets --model stable --left .36 .18 .17
.venv/bin/python scripts/run_ufo_tasks.py hand --asset-root ../rj-tasks/assets --model 192m --left .36 .18 .17
```

## 统一日志和回放

任务与基线相机仿真共用 `.local/camera_demo/run_YYYYMMDD_HHMMSS_PID/`，启动会打印 `Logs:` 和绝对路径。每次运行单独建目录，重名自动加序号。若原相机命令自定义了 `--output DIR`，任务命令也传相同参数。相对父目录按仓库根解析。旧 `--out DIR` 仍指向精确的新目录，相对当前工作目录解析，两者不可同时使用。旧日志保留原位。

- `control.log` 记录任务、模型、反馈、MuJoCo 版本、结果或异常。成功完成仿真后，`control_metrics.json` 包含步数、控制计时与任务指标。任务没有视觉帧，不生成视觉日志。
- `request.json`、`summary.json` 和 `execution.npz` 保存输入、结果与轨迹。任务时延按全程 50 Hz 指令和传感器处理计算，视频时延窗口及跌倒判据不同，不直接横比。
- 实机的 `.local/workstation_runs/` 和录像的 `output/record/` 保持不变。

把下面的两个占位路径换成对应任务打印的日志目录。

```bash
.venv/bin/python scripts/view_ufo_tasks.py .local/camera_demo/run_STABLE --compare .local/camera_demo/run_192M --meshes ../rj-tasks/assets/g1_h/meshes
```

金色为当前目标，青色和紫色为两条实测路径。按 V 切换机器人。无窗口核对可加 `--check-only`。预设任务对齐目标，交互任务逐拍对齐输入。两者都要求初态、反馈模式、手别及 yaw 开关一致。

## 预设参数

- 默认 `--model stable` 用 LAFAN 和 yaw C16000，`--model 192m` 用新底座及研究版 C14000。各自使用配套的 B 和 Actor，加载时校验哈希。两边都加 `--no-yaw` 可对比裸策略。关闭后稳定版在部分方向出现自接触，仅作诊断。
- 默认 `--feedback h` 用 200 Hz IMU 与关节驱动 H，每 20 ms 更新控制。仿真假设启动时静止一秒，初始坐标和朝向已知。`shadow` 用仿真真值控制并旁路记录 H，`truth` 仅用真值。H 失效时无真值接管。
- 到点坐标为世界系米数，默认初态朝 +X，左侧为 +Y。可用 `--start X Y --yaw-deg 30` 改起点。默认 7 秒，加入 `--switch 1.30 -.34 -.65 --seconds 8` 可中途换目标，多次切换需按时间递增。
- 掌心跟踪位置，可单独给左手或右手。默认躯干系，`--frame world` 给世界系绝对坐标。静态目标默认移动 1.6 秒并保持 1 秒，支持 `--seconds` 和 `--hold`。用 `--csv path.csv --hands both` 替代左右坐标可跟踪 50 Hz 轨迹，每行左 XYZ、右 XYZ，米制，无表头。单手用 `left` 或 `right` 和三列。首个目标相对初始掌心及相邻采样间每手最多移动 9 mm。可用 `--joints` 指定 29 个控制顺序的初始关节角，单位为弧度。行走和手部是独立任务。

## 读结果

查看 `summary.json` 中的 `end_cm`、`rms_cm`、`h_end_cm`、`invalid_control_ticks` 和 `control_p99_ms`。到点要求末秒全程距目标 ≤15 cm 且位置跨度 ≤8 cm。手部要求各手 RMS ≤5 cm 且足部最大偏移 ≤3 cm。两项还要通过接触、跌倒、腾空和限位检查。

`tracking_ok` 记录物理达标，`motion_ok` 还要求没有 H 失效控制拍。运动未通过时程序返回 2，运动通过但时延超标时返回 3，均可查看 `execution.npz`。加 `--clock` 检查含仿真和调度的 20 ms 周期。异常中断请看 `failure.txt`，控制途中还会保留 `partial.npz`。

前期单核预设仿真中，H 闭环下 14 组到点的平均终点误差为 5.70 / 3.68 cm，10 组掌心的总体 RMS 为 1.43 / 1.50 cm（稳定版 / 192M）。到点再要求 H 无失效控制拍时只通过 5/14 和 6/14。两版都出现 120 秒累计漂移和按时钟运行超时。尚未验证实机与目标笔记本。
