# UFO 到点和掌心控制对比

从 RoboJuDo 仓库根目录运行。入口只运行 G1 MuJoCo 仿真，不打开 DDS 或连接机器人。原视频和实机启动方式保持不变。每次用新的输出目录。

## 准备

使用独立的 Linux x86-64 环境。G1-H-v1 的动态库需要 glibc ≥ 2.29 和 **MuJoCo 3.8.1**。原部署的 `requirements-control.txt` 锁定 3.4.0，请保留原环境。下面按验证环境的 Python 3.10 和主要依赖单独安装。

```bash
python3.10 -m venv ../rj-tasks-venv
source ../rj-tasks-venv/bin/activate
python -m pip install torch==2.7.1 numpy==1.26.4 scipy==1.15.3 onnxruntime==1.23.2 mujoco==3.8.1 'pydantic>=2.12,<3' tqdm
mkdir -p ../rj-tasks
tar -xzf ../roboh_assets.tar.gz -C ../rj-tasks
(cd ../rj-tasks/assets && sha256sum -c SHA256SUMS)
python tests/test_g1_h.py --release ../rj-tasks/assets/g1_h
```

离线包另行提供，SHA-256 为 `5abc6dd7e9fbf9ad3f9d1e1014e11b9dc0fdff92c0c33c1877a11273070f51fb`。保留 `assets/` 下的 `ufo_c_full4/`、`backward_encoder.onnx`、`ufo_192m/assets/` 和 `g1_h/`（含 meshes）。无需安装状态估计项目。H 的发布库保留构建机器的搜索路径，换机先通过上面的加载检查。

## 同目标比较

```bash
python scripts/run_ufo_tasks.py walk --asset-root ../rj-tasks/assets --model stable --feedback h --target 1 0 --out ../rj-tasks/stable
python scripts/run_ufo_tasks.py walk --asset-root ../rj-tasks/assets --model 192m --feedback h --target 1 0 --out ../rj-tasks/192m
python scripts/view_ufo_tasks.py ../rj-tasks/stable --compare ../rj-tasks/192m --meshes ../rj-tasks/assets/g1_h/meshes
```

金色为当前目标，青色和紫色为两条实测路径。按 V 切换机器人。无窗口核对可加 `--check-only`。回放要求相同的目标序列、初态、反馈模式和 yaw 开关。

```bash
python scripts/run_ufo_tasks.py hand --asset-root ../rj-tasks/assets --model stable --feedback h --frame torso --left .36 .18 .17 --right .33 -.21 .12 --out ../rj-tasks/hands-stable
python scripts/run_ufo_tasks.py hand --asset-root ../rj-tasks/assets --model 192m --feedback h --frame torso --left .36 .18 .17 --right .33 -.21 .12 --out ../rj-tasks/hands-192m
```

- 默认 `--model stable` 用 LAFAN 和 yaw C16000，`--model 192m` 用新底座及研究版 C14000。各自使用配套的 B 和 Actor，加载时校验哈希。两边都加 `--no-yaw` 可对比裸策略。关闭后稳定版在部分方向出现自接触，仅作诊断。
- 默认 `--feedback h` 用 200 Hz IMU 与关节驱动 H，每 20 ms 更新控制。仿真假设启动时静止一秒，初始坐标和朝向已知。`shadow` 用仿真真值控制并旁路记录 H，`truth` 仅用真值。H 失效时无真值接管。
- 到点坐标为世界系米数，默认初态朝 +X，左侧为 +Y。可用 `--start X Y --yaw-deg 30` 改起点。默认 7 秒，加入 `--switch 1.30 -.34 -.65 --seconds 8` 可中途换目标，多次切换需按时间递增。
- 掌心跟踪位置，可单独给左手或右手。默认躯干系，`--frame world` 给世界系绝对坐标。静态目标默认移动 1.6 秒并保持 1 秒，支持 `--seconds` 和 `--hold`。用 `--csv path.csv --hands both` 替代左右坐标可跟踪 50 Hz 轨迹，每行左 XYZ、右 XYZ，米制，无表头。单手用 `left` 或 `right` 和三列。首个目标相对初始掌心及相邻采样间每手最多移动 9 mm。可用 `--joints` 指定 29 个控制顺序的初始关节角，单位为弧度。行走和手部是独立任务。

## 读结果

查看 `summary.json` 中的 `end_cm`、`rms_cm`、`h_end_cm`、`invalid_control_ticks` 和 `control_p99_ms`。到点要求末秒全程距目标 ≤15 cm 且位置跨度 ≤8 cm。手部要求各手 RMS ≤5 cm 且足部最大偏移 ≤3 cm。两项还要通过接触、跌倒、腾空和限位检查。

`tracking_ok` 记录物理达标，`motion_ok` 还要求没有 H 失效控制拍。运动未通过时程序返回 2，运动通过但时延超标时返回 3，均可查看 `execution.npz`。加 `--clock` 检查含仿真和调度的 20 ms 周期。异常中断请看 `failure.txt`，控制途中还会保留 `partial.npz`。

单核仿真中，H 闭环下 14 组到点的平均终点误差为 5.70 / 3.68 cm，10 组掌心的总体 RMS 为 1.43 / 1.50 cm（稳定版 / 192M）。到点再要求 H 无失效控制拍时只通过 5/14 和 6/14。两版都出现 120 秒累计漂移和按时钟运行超时。尚未验证实机与目标笔记本。
