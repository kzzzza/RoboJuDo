# MT 位置反馈实验

适用于 `codex/ufo-unified-video` 的 Teacher + C_full4 单 UFO 视频链路。MT 与 H 都读取骨盆 IMU 和实测关节。MT 不需要加装外部定位硬件。两者都提供相对启动点的里程计，长时间可能漂移，没有房间绝对坐标。当前验证范围为服务器仿真，未验证 4060、真实 G1 或长时间运行。

## 1. 准备一次

沿用已装好的控制和视觉环境。先完成[固定相机标定并放置 token.npz](../experiment.md)。单独取得 `mt2-precise-linux-x86_64.tar.gz` 后，放在 RoboJuDo 仓库上一级。仅在新的目标目录解压。需要 Linux x86-64、glibc ≥ 2.29、libstdc++ 支持 CXXABI_1.3.11。采用通用指令集构建，勿用 S4 原机编译的动态库替换它。

```bash
echo '0b34d307fae3ed1ff57cae99e73c48e4b0aa2853273da54421c4a5a346da4ba5  ../mt2-precise-linux-x86_64.tar.gz' | sha256sum -c -
mkdir -p ../rj-mt
tar -xzf ../mt2-precise-linux-x86_64.tar.gz -C ../rj-mt
.venv/bin/python scripts/setup_ufo_tasks.py
.venv/bin/python scripts/check_ufo_mt.py --mt-release ../rj-mt/release
```

只在校验成功后继续。安装脚本复用 H 所需的隔离 MuJoCo 3.8.1。检查脚本用合成静止输入验证文件、ABI 和估计器，不连接 DDS。原包的 `inference.py`、`startup.py`、`g1.mjb`、`joint.so`、`predictor.npz`、`interface.json` 及其他清单文件必须同时保留。源码分支不含这些资产。

## 2. 摄像头仿真

```bash
.venv/bin/python scripts/run_ufo_camera_demo.py \
  --ufo-only --control-input keyboard --mouse-hands \
  --camera-backend k4a --camera 0 --vision-profile low-latency \
  --xy-config .local/xy/camera.json --mt-release ../rj-mt/release
```

按 A 等预备姿态完成。确认机器人静止直立后按 Y，继续保持静止至少 3 秒。MT 和 AHRS 共用连续 600 拍静止数据。进入 WALK 后让操纵杆回中，再按 B 启动视频跟踪。Y/X 返回行走。B 只重置视频与参考对齐，保留本体估计和 Actor 历史。R2 或空格请求停止。恢复前重新完成预备和标定。其他输入见[手柄与键鼠](edit_inputs.md)。

先测静止、原地转向，再测前后和侧移。记录 5–30 秒内的漂移、脚滑、回退和控制周期。对照 H 时只把 `--mt-release ../rj-mt/release` 改成 `--h-release ../rj-tasks/assets/g1_h`。省去这两个定位选项即可关闭本体位置反馈。

## 3. 坐标和保护

- 人物目标来自标定后的视觉参考。MT 使用 200 Hz 同步原始角速度、比力、29 维实测角度和 29 维角速度，关节按名字重排。输出的 IMU 点位移和速度经安装杆臂换算至骨盆。XY 误差在 MT 的启动坐标系中对齐，投到参考当前航向后修正 B 输入。50 Hz 控制器继续使用原 AHRS 驱动 C_full4 与 Actor。MT 速度只记录，未增加速度反馈项。
- MT 状态 0 表示本拍未做常规接触更新，1 为常规更新，2 为速度重捕获。首次常规更新后允许短时惯性传播，连续超过 10 个 200 Hz 无更新样本则标记无效，直到常规更新恢复。无效期间衰减位置修正，连续超过 5 个 50 Hz 控制周期则回到行走。视觉失效直接退出跟踪，恢复后需重新按 B。时基断裂、数值异常、进程失效会锁定保护停止。H 的状态语义保持原样。
- 同一日志目录下的 `control_metrics.json` 记录 `samples[].position_source`（none/h/mt）、`position_valid`、`position_status`、`position_lost`、`position_xy`、`position_vxy`、`position_yaw`。位移为米，速度为米每秒，航向为弧度。H 保留 `h_valid`，其航向仍读 AHRS。无效位置为 null。检查 `dual_policy.events`、`dual_policy.estimator` 和 `control_timing` 以区分失效回退与超时。
