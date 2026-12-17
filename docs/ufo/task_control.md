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

## 同目标比较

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

金色为当前目标，青色和紫色为两条实测路径。按 V 切换机器人。无窗口核对可加 `--check-only`。回放要求相同目标、初态、反馈模式和 yaw 开关。

## 参数

- 默认 `--model stable` 用 LAFAN 和 yaw C16000，`--model 192m` 用新底座及研究版 C14000。各自使用配套的 B 和 Actor，加载时校验哈希。两边都加 `--no-yaw` 可对比裸策略。关闭后稳定版在部分方向出现自接触，仅作诊断。
- 默认 `--feedback h` 用 200 Hz IMU 与关节驱动 H，每 20 ms 更新控制。仿真假设启动时静止一秒，初始坐标和朝向已知。`shadow` 用仿真真值控制并旁路记录 H，`truth` 仅用真值。H 失效时无真值接管。
- 到点坐标为世界系米数，默认初态朝 +X，左侧为 +Y。可用 `--start X Y --yaw-deg 30` 改起点。默认 7 秒，加入 `--switch 1.30 -.34 -.65 --seconds 8` 可中途换目标，多次切换需按时间递增。
- 掌心跟踪位置，可单独给左手或右手。默认躯干系，`--frame world` 给世界系绝对坐标。静态目标默认移动 1.6 秒并保持 1 秒，支持 `--seconds` 和 `--hold`。用 `--csv path.csv --hands both` 替代左右坐标可跟踪 50 Hz 轨迹，每行左 XYZ、右 XYZ，米制，无表头。单手用 `left` 或 `right` 和三列。首个目标相对初始掌心及相邻采样间每手最多移动 9 mm。可用 `--joints` 指定 29 个控制顺序的初始关节角，单位为弧度。行走和手部是独立任务。

## 读结果

查看 `summary.json` 中的 `end_cm`、`rms_cm`、`h_end_cm`、`invalid_control_ticks` 和 `control_p99_ms`。到点要求末秒全程距目标 ≤15 cm 且位置跨度 ≤8 cm。手部要求各手 RMS ≤5 cm 且足部最大偏移 ≤3 cm。两项还要通过接触、跌倒、腾空和限位检查。

`tracking_ok` 记录物理达标，`motion_ok` 还要求没有 H 失效控制拍。运动未通过时程序返回 2，运动通过但时延超标时返回 3，均可查看 `execution.npz`。加 `--clock` 检查含仿真和调度的 20 ms 周期。异常中断请看 `failure.txt`，控制途中还会保留 `partial.npz`。

单核仿真中，H 闭环下 14 组到点的平均终点误差为 5.70 / 3.68 cm，10 组掌心的总体 RMS 为 1.43 / 1.50 cm（稳定版 / 192M）。到点再要求 H 无失效控制拍时只通过 5/14 和 6/14。两版都出现 120 秒累计漂移和按时钟运行超时。尚未验证实机与目标笔记本。
