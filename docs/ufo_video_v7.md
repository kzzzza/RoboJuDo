# 新 TCN-GRU 与 V7 工作站视频控制

旧 M0、TCN、AMO、Jetson/SSH 配置保持原行为。新选项相互独立：

| 选择 | 视觉输出 | 控制模型／操作 |
|---|---|---|
| `--variant tcn-gru` | 新头的 z；旧 RZ02 协议 | 原 M0 Actor，原操作流程；`--with-amo` 可选 |
| `--policy-version v7` | 同帧 z、根位置、wxyz 四元数；RZ03 协议 | V7 Actor、独立传感估计进程、AMO 标定流程 |

`m0` 默认仍使用旧 `tcn`。`v7` 自动选择 `tcn-gru` 并启用 AMO，显式指定其他视觉变体会报错。V7 的机器人反馈到估计、控制、视觉分别在三个进程运行；只有控制进程拥有一个 DDS 订阅器和一个命令发布器。机器人端不部署模型。

## 本地安装

复用项目 `.venv`（CPU 控制、Torch、SciPy、MuJoCo、官方 SDK）和 `.venv-video`（CUDA 视觉）。不安装到基础 Conda 环境。官方 SDK 仍固定 `814556d15970dd2ecf1c9984e845ca02ab07e206`，初次安装见 `scripts/setup_unitree_workstation.sh`。不需额外 pip 安装包内估计器，它通过独立模块名称从项目内加载。

在仓库根目录安装用户提供的两个只读包：

```bash
PYTHONPATH=. .venv/bin/python scripts/setup_ufo_v7_models.py \
  --v7-package /home/kz/my_modle/v7-deployment-20261115.zip \
  --tcn-gru-package /home/kz/my_modle/causal_tcn_gru_20261114.zip
```

目标为 `.local/ufo_v7/`、`.local/ufo_tcn_gru/`；已有目录会报错，不覆盖权重。原 ZIP 不修改。安装核对 manifest、源码清单、权重和训练快照 SHA；启动时再次核对文件 SHA。保留原许可证、文档与任务样本。缓存和运行产物均在项目 `.local/`，不向 `my_data`、`my_models`、`my_modle` 新建文件。

新 RootHead 严格加载包内全部参数与尺度，使用 FP32；检测／HMR2／TCAM 沿用已验证的加速前端。30Hz 逻辑时间轴、50 帧 TCAM 窗口保持不变。14 帧 TCN 历史、GRU 隐状态与根状态持续保存，只输入新增 u；人物丢失、视频切换或流重启时复位。其 `velocity/omega` 是占位零值，不用于控制。

## 本机运行

旧 Pipeline 仅更换视觉头：

```bash
PYTHONPATH=. .venv/bin/python scripts/run_ufo_camera_demo.py \
  --camera-backend opencv --camera 0 --variant tcn-gru --with-amo
```

新 V7 本机仿真（不连接机器人）：

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
.venv/bin/python scripts/run_ufo_camera_demo.py \
  --camera-backend opencv --camera 0 --policy-version v7
```

若本机原始画面方向仍与之前相同，可加 `--camera-rotate 270`；默认不旋转。按键在仿真窗口：A/Y/B/X；空格对应 R2，方向键行走、J/L 转向。相机完整人体入画且经过约 50 帧窗口预热后才有有效 z。

必须指定 `--policy-version v7` 才运行新流程；入口默认是普通 M0，其键盘 R 用于开始视频跟踪，A/Y/B 适用于 AMO 或 V7 模式。启动终端与仿真窗口右上角会提示当前模式／状态。按键支持短按，按下与松开在同一个 20ms 轮询间隔中也只触发一次。

如果出现 `STOPPED / FAULT LOCKED`，先查看本次 `control.log`；硬故障锁定不能靠 A/Y/B 清除，需要修复原因并重启。项目内查看器兼容层修正了 MuJoCo 3.4 下拖动／滚轮缺少 `MjvScene` 参数、双击选择把数组赋给 `skinselect` 整数的错误，避免鼠标交互导致策略锁定；未修改第三方 Git 子模块。

V7 专用仿真使用相同机器人 XML、模型与 PD 参数，物理积分细分到 1ms。独立仿真线程生成真实 200Hz 传感器样本，50Hz 控制不再批量推动四帧传感数据；原来的 5ms Euler 积分会激发高阻尼手臂关节的数值振荡，使静稳标定无法通过。仿真位置／速度真值只用于测试诊断，不能输入 V7 Actor。

V7 统一入口先加载并预热视觉，再启动控制，避免视觉首次导入／编译影响运行中的估计环。仿真的显式外部支撑夹具在 A 阶段保持初始直立根位姿，正常 R2 后模拟操作员重新吊起直立；这不是策略自主站起，也不改变真实机器人 R2 的位置保持行为。

## A → Y → B 与标定

1. 启动加载并预热模型，保持未使能，A 前零关节命令。
2. A：3 秒从实测关节角到 AMO 默认姿态，等待 Y；此阶段需要外部支撑。
3. Y：0.5 秒进入 AMO。摇杆在死区内连续 0.5 秒后才开放行走。
4. AMO 中 B：要求新鲜的 z／根位姿；0.5 秒将速度指令降零，继续 AMO 零速主动站立，创建新标定代号并重置估计器。
5. 包内条件要求连续 100 个静稳样本：角速度范数 <0.15rad/s，所有关节速度绝对值 <0.5rad/s，比力范数距离 9.81 小于 1m/s²，倾斜 <30°，足接触支持概率 ≥0.8。任何不满足都会重新累计；不放宽模型原条件。
6. 标定成功且代号、估计、视觉仍有效时，以当前估计和当前视频根建立固定 SE(3) 对齐，再用 0.5 秒接入 V7。接管时不再次清空估计器。最长 10 秒；失败回 AMO，需重新 B。
7. Y/X、人物丢失、视觉超过 200ms 或会话变化：0.5 秒回 AMO，先锁零速，回中后恢复行走。视觉恢复不自动接管。
8. R2 优先停止推理，新鲜反馈下保持实测位置；过期则停止发送。释放后重新 A→Y→B。通信、估计、模型和姿态故障锁定，按键不能清除。

按键均使用上升沿，优先级 R2→Y/X→B→A；提前按住的按键不排队。AMO 行走仅由摇杆控制；V7 全局指令来自视频根运动，位移米制 1:1。每次成功标定重新锚定，连续新包按源时间差分得到平面速度；重复读取不差分，不外推或滤波。V7 正常低接触置信度 0 仍使用模型的局部 Actor 退化机制。

## 传感与动作契约

原始反馈有界保存，包含设备 tick、接收时刻、原始陀螺、加速度计比力与具名 29 关节 q/dq。原生 200Hz 直接消费；经预检确认的 500Hz／毫秒设备 tick，使用相邻完整样本插值至 200Hz。重复、乱序、缺样、CRC 错误或缓冲溢出锁定故障，不能丢弃旧队列再伪装成连续序列。反馈快照时效 100ms，V7 控制使用的估计时效 20ms，目标计算上限 100ms。

CRC／重复 tick 不刷新反馈时间。流完整性故障后仍接收后续有效的最新反馈，以便显式发送实测位置保持；估计与策略目标保持锁定，不把恢复后的序列接回原估计器。未知机型、无效关节或 IMU 等硬件反馈错误则拒绝该反馈。

冻结接触网络、FK 和 float64 InEKF 使用原包的 IMU 外参与 bias／重力处理。原始比力不减去重力，静止时范数应约 9.81m/s²。局部观测与全局估计来自同一个原子估计快照。Actor 输入 `obs[481]` 与 `z[256]`，字段、四帧历史、裁剪与包内运行器对照；Actor 自带归一化，外部不重复归一化。

目标为 `default_q + clip(5*action,-5,5)*action_target_scale`，按关节名称重排，切换时插值目标及增益，最后经过 `RealTargetGuard`。只有成功发送后，才将实际目标反算成 ±5 动作历史；失败输出不记为执行。R2 保持也记录实际成功的目标。

两个 CPU 环自动绑定到不同性能核心，V7 视觉使用第三个核心，避免混合 CPU 在效率核心上产生较大尾延迟；只改变自身进程，不修改系统 governor。可显式设 `UFO_V7_CONTROL_CPU`、`UFO_V7_ESTIMATOR_CPU`、`UFO_V7_VISION_CPU` 为不同可用逻辑 CPU；避免使用同一物理核的两个 SMT 线程。两个 CPU 环运行期间关闭循环垃圾回收，正常引用计数仍工作，控制退出时恢复原设置。控制侧 Torch 与 BLAS 使用单线程。

## 只读预检与真机入口

有线／无线均显式指定网卡。沿用 [工作站网络说明](ufo_video_workstation.md) 的 IP、DDS、防火墙要求；不自动回退到机器人端中转。

本机合成预算检查：

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
.venv/bin/python scripts/check_ufo_v7.py --seconds 10
```

真机只读检查（不创建 LowCmd 发布器、不释放运控、不运行动作）：

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
.venv/bin/python scripts/check_ufo_v7.py --net-if enp8s0 --read-only \
  --output .local/ufo_v7/hardware-readonly.json
```

检查设备时基相对主机经过时间误差 ≤2%、实际反馈周期 2ms／5ms、连续性、IMU 比力与并发预算。估计计算 P99 必须 <5ms，控制计算 P99 <20ms，采纳的估计年龄均 ≤20ms。通过的只读检查写入 `.local/ufo_v7/real_readiness.json`，绑定模型哈希、网卡，有效一小时；重新检查失败会使旧凭证失效。合成检查不能生成真机准入凭证。

后续现场验收时，仍需设置 `UFO_REAL_ROBOT_OK=1`，再运行：

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UFO_REAL_ROBOT_OK=1 \
.venv/bin/python scripts/run_ufo_workstation_real.py \
  --net-if enp8s0 --camera-backend opencv --camera 0 --policy-version v7
```

这条命令会执行官方运控释放检查，随后等待操作员 A/Y/B；本轮开发没有执行它。

## 验证与指标

`tests/test_ufo_v7.py`、`test_ufo_v7_state.py` 覆盖模型分块、协议、重采样、481 维观测／Actor 对照、历史、标定代号、失效回退和停止。`tests/helpers/ufo_v7_dds.py --hz 200|500` 强制 domain 121、lo、禁用组播；只能模拟通信，不能证明真机稳定。

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
.venv/bin/python -m pytest tests/test_ufo_v7.py tests/test_ufo_v7_state.py -q
```

可选集成测试用 `ROBOJUDO_V7_INTEGRATION=1` 运行 `tests/test_ufo_v7_integration.py`。短时仿真状态机通过不等于持续站稳；本轮固定任务首帧 z 的持续接管试验曾触发姿态保护，详见验收记录。保持原权重及策略参数，不用放宽保护来获得“通过”。现场动作稳定性需要后续验收。

统一入口保存 vision/control 日志、指标与退出原因。视觉更新率与 50Hz 控制频率分别记录；每次 V7 发送记录 `capture_to_send_s`、`produce_to_send_s`、`estimate_age_at_send_s`、估计设备时间和标定代号。全程计数／最大耗时不随滚动样本覆盖，P95/P99 统计注明采样范围。当前验证结果见 [V7 本机验收记录](ufo_video_v7_validation.md)。
