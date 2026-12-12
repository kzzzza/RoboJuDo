# UFO 开发说明（Agent）

维护范围：G1 的 M0、C_full4 selected16000 控制，TCN、TCN-GRU、teacher 视觉；AMO 为辅助站立/回退。
人类操作入口见 [环境准备](environment.md) 和 [运行命令](deployment.md)。实现以当前代码为准。

## 1. 接口与模块

保持 RoboJuDo 原生 `Policy / PolicyWrapper / Controller / Environment / Pipeline` 和 `Registry`。
`run_pipeline.py -c <配置>` 使用 `ConfigManager`，不要在脚本中另建控制框架。

单周期：`Environment.update/get_data → CtrlManager → PolicyWrapper.get_observation/get_pd_target → Environment.step → callbacks`。
`DoFAdapter` 按关节名称重排反馈和目标；PolicyWrapper 加默认关节角，环境按策略关节名合并 PD 增益。
环境四元数 xyzw，视觉根四元数 wxyz，关节角为弧度。

| 模块 | 职责 |
| --- | --- |
| `policy/ufo_m0_policy.py` | M0 Actor、运动文件/B 输入与历史 |
| `policy/ufo_heading_policy.py` | C_full4 的观测历史、yaw 对齐、实际发送回写 |
| `policy/ufo_c_full4_policy.py` | selected16000 z 修正与冻结 Actor |
| `pipeline/ufo_m0_pipeline.py` | M0 无 AMO 流程，基于 RlPipeline |
| `pipeline/ufo_amo_pipeline.py` | 直接基于 Pipeline 的 A/Y/B、AMO 切换与视觉重置 |
| `pipeline/ufo_heading_pipeline.py` | 未注册的公共 AHRS/标定/发送生命周期，继承 UfoAmoPipeline |
| `pipeline/ufo_c_full4_pipeline.py` | 注册的 C_full4 Pipeline，继承 UfoHeadingPipeline |
| `pipeline/ufo_runtime.py` | 反馈检查、参考源等公共小方法 |
| `estimation/sensor_stream.py` | 样本、设备时钟、重采样、错误契约 |
| `estimation/ahrs_sensor.py`、`ahrs_math.py` | 独立进程 200 Hz FP32 AHRS，无视觉、FK、接触网络依赖 |
| `config/g1/{policy,env,pipeline}/` | 各层参数；`g1_ufo_video_cfg.py` 仅组合注册 |
| `video/backends/` | 视觉后端原生 Registry 惰性加载、outputs 能力声明 |
| `deploy/` | 统一模型选择、参数、进程启动/清理与报告，scripts 为薄入口 |

架构沿用 Git `70144b3`，保留后续 M0、通用渲染、工作站 DDS、AMO、视觉加速和 teacher。
V7/V8 专属策略与配置已移除；旧 `--policy-version v8` 必须报错，不能替换成 C_full4。
`SensorMujocoEnv/raw_sensor_stream`、AHRS 和 heading 生命周期是保留模型所需公共实现。
YOLOv8x 是共享人物检测器，不能因名称含 v8 删除。

## 2. 模型计算契约

**M0**：721 维输入为 local465 + z256；local 含当前状态及四帧历史，按特征分组、新到旧、先读后写。
输出 29 维。动作处理、历史与现有限幅关系必须保持原实现，不能在重构中修改。
支持三种视觉 z，也保留运动文件测试、潜变量回放和原有 M0 SSH 链路。

**C_full4**：725 维输入为 local465、原 z256、四维 heading：
`sin(error), cos(error), sin(command_yaw), cos(command_yaw)`，
`error = command_yaw - estimated_yaw - fix_yaw`。
MLP 为 725→256→256→256、ELU；`u=z+MLP(...)`，按原 z 范数归一化。
`norm(u)<1e-6` 返回原 z，记录 fallback；冻结 Actor 接收 `[local465, corrected_z256]`，输出 29 维。
目标为 `default + 5 * clip(raw,-1,1) * pd_scale`，只加一次默认角。
现有 G1 反馈已为关节坐标，encoder_bias=0；不引入未测量偏置。
只在成功发送后用实际经过插值/限幅的目标回写动作历史；发送失败不能写入期望动作。

C_full4 `.pt` 为 state_dict checkpoint，不是 TorchScript。只允许 selected16000 固定 SHA：
`d67eda4c55b1c06fcb9e818d0a1ef3e0a98f5fd914ea663c00ff93e8cfcec4b7`。
`weights_only=True` 加固定 NumPy RNG 容器白名单；不执行 checkpoint 中训练器或在线 WM。
`video/c_full4_assets.py` 校验供应源、契约、冻结 Actor、关节、PD 和模型身份。
不要修改供应包源码、权重、manifest 或校验值来绕过加载错误。

**yaw**：B 标定建立视觉相对航向，逐新帧展开 ±π；重复帧不重复积分，会话变化要求重新标定。
AHRS 陀螺积分估计机器人相对 yaw，重力纠正 roll/pitch，不能消除长期 yaw 漂移。
`fix_yaw` 只影响误差特征，不修改 AHRS 和视觉数据。TRACKING 中键盘 `[`/`]` 每次 ±5°；
真机 RightX 需先回中（≤0.2），再达到 ±0.5，单次偏转只调整一次。
Y/X/R2 优先，不缓存非 TRACKING 补偿；成功重新 B 标定/reset 清零。
使用 `UFO_CONTROL_CPU / UFO_ESTIMATOR_CPU / UFO_VISION_CPU / UFO_ACTOR_CPU` 配置绑核。
前三个旧 `UFO_V7_*` 名称仍由 `cpu_override` 兼容读取并提示，新名称优先。

## 3. 视觉和传输

`VisionBackend` 提供 `process(frames, finalize=False)`、`reset()`、`finish()`、`close()`；
`run()` 保留 worker 的实时队列和完整文件语义。共用采集、检测框、预览、传输、指标。
`CONTROL_MODELS` 声明策略输入需求；M0 接受所有三种，C_full4 仅接受提供同帧 z/root 的 TCN-GRU、teacher。
能力不匹配在创建硬件环境前拒绝。TCN 不提供根姿态，禁止拼接其他帧 root 凑接口。

RZ02/RZ03 保持时间戳、会话、源帧、逻辑帧、EOF/人物丢失语义：
TCN=1、TCN-GRU=3、teacher=5；退休编号 0/2/4 不复用。
z 为有限 float32[256]、范数 16；RZ03 带根位置[3]和 wxyz 四元数[4]。
`held` 标志值 4 表示实时人物漏检复用，发送端/接收端需同版本。
连续第 1～9 个实际检测帧漏检复用最后有效 z/root；第 10 帧报告丢人并复位。
恢复检测清零计数；尚无有效参考则不生成替代动作。复用保留原 capture/source frame，
新 produced_time 表示本次复用决定；held 时效按 produced_time，普通参考仍按 capture_time。
断流、EOF、反馈故障和 R2 不享受该宽限。文件离线算法不套用实时宽限。

TCN-GRU RootHead 为 FP32，14 帧 TCN 历史与 GRU 状态只消费新增 u，人物/会话变化复位。
`auto` 在 CUDA 实时相机选择低延迟；`legacy` 为普通路径；`low-latency` 使用 GPU 特征/时序状态。
HMR2/检测后端可为 Torch 或 TensorRT；缓存校验源码哈希、Torch、GPU/device、TRT 版本，
不匹配必须重建，不可宣称模型包里的 engine 可跨 GPU 直接用。
完整视频窗口和因果实时窗口不同，不得用离线输出声称实时路径等价。

## 4. teacher 的实际计算

`RGB → YOLOv8x → HMR2 → TCAM 最新 u1024 → Decoder → 原始姿态历史 → StateAdapter → B → z256`。
参考 `robojudo_ly@d13ec2762c1784cbaec9ac9781077c97ffe2536c` 的因果时序，
保留本仓库 UFO B/Actor、骨盆 yaw 和传输；不移植该仓库的 u Actor、躯干 yaw 或 TCP 协议。

`g1_decoder_contact.pt` 只加载 `decoder_state_dict`，不实例化接触网络。
Decoder 原始输出 38 维：根位置3、旋转6D、关节29；转换为同帧骨盆位置与 wxyz 四元数。
每次只解码最新 u，在 30 Hz 网格保存最近 50 个过去实际预测，首帧左侧填充，跳帧保持上次姿态，
TCAM 过去上下文每4个逻辑样本更新。不会用当前窗口重算过去姿态，没有未来播放缓冲。
没有接触预测、IK、姿态滤波、落地或非穿地修正。
StateAdapter 的关节映射、FK、速度差分及原约定速度平滑仍是 B 输入契约：生成 state64、privileged463。
Decoder FP32，B 为单线程 ONNX CPU；普通/加速路径共用 Decoder/B。

模型来自 `.local/rgb_bfm/original_pipeline`，供应 manifest 210 文件全量验证；目录名不代表还支持 Original 接口。
共享特征代码、机器人 XML/mesh、B 及源码不得整目录删除。
teacher 实时模式不等价于原包完整视频离线教师，静止抖动/步态质量仍需现场验证。

## 5. 启动、回退和故障

M0+AMO 与 C_full4 共用 A→初始化3s→PREPARED→Y→AMO→B 流程。
M0 B 后执行原 settle/neutral/切换；C_full4 B 后 SETTLING 0.5s、CALIBRATING、TO_UFO 0.5s、TRACKING。
AHRS 需连续200个静止样本（200 Hz）：gyro<0.15 rad/s、关节速度<0.5 rad/s、
加速度模长距9.81小于1、竖直夹角<30°；不稳定清空计数，标定超时10s回 AMO 可重试。
原始样本检查/重采样在 `sensor_stream`；AHRS 仍按0.005s积分，raw 缓冲512。

| 当前检查 | 行为 |
| --- | --- |
| Y/X、人物丢失、视觉过期/EOF、会话变化 | TRACKING 通过原切换回 AMO；需再 B |
| B 时参考无效或缺 root | 拒绝进入 C_full4，记录 B_rejected |
| 标定中视觉失效、Y/X、超时 | 回 AMO |
| teacher 重置失败/5s超时 | 回 AMO，不锁硬件故障 |
| R2（sim 空格） | STOPPED，优先于模型推理 |
| 反馈、传感、AHRS、目标有效性等运行时异常 | 故障锁定；仅反馈新鲜时允许明确的 hold 发送 |

C_full4 real lowstate 300ms、估计150ms、视觉200ms；sim 视觉300ms。
teacher 通过 backend.reference_max_age_s 将控制端参考年龄/断流及 heading 视觉预算统一设为500ms。
标定完成、Actor 前和实际发送前仍检查估计时效；不要只放宽接收端而忽略发送端所用快照年龄。
独立真机只读预检、P99 准入、readiness 文件已删除；授权 `UFO_REAL_ROBOT_OK=1`、模型加载验证、
A/Y/B、反馈 watchdog、关节目标守卫和运行时估计检查仍保留。
M0 无 AMO、文件回放、SSH 的历史流程与 A/Y/B 流程不同，不可一概描述为同一状态机。

**teacher B 重置**：本地 camera/workstation 的 M0+AMO、C_full4 使用 `UFO_VISION_RESET_SOCKET` 独立请求/确认通道。
控制端 B 上升沿进入 RESETTING_VISION，保持 AMO。视觉推理线程在下次预处理前清空检测跟踪、
TCAM、Decoder/B 历史、root/held，产生新会话并幂等确认请求编号/截止采集时间；丢弃此前采集帧。
控制端只接受对应新会话、重置后采集、有效非 held 的参考，再执行原 B 标定。
长按 B 不重复重置；Y/X取消、R2停止后迟到确认不能自动启动。文件/SSH/M0无AMO/TCN/TCN-GRU不自动重置。

## 6. 渲染、录制和日志

`SensorMujocoEnv` 物理线程、200Hz传感和独立渲染 MjData 保持分离。
锁内只复制状态；GL、编码、磁盘和等待 IPC 都在锁外或独立进程，防止显示阻塞控制。

sim `--display_ref`（仅 teacher）与录像共用 RGB + 四个视图：参考跟随、执行跟随、参考固定、执行固定。
跟随只平移相机不旋转 yaw、无地面网格；固定俯视位置/方向不动，两边同 FOV，根据包围范围由45°扩大，
以同尺度包含 START 和机器人。地面网格通常0.5m，极端位移可粗化并标注；START 带初始航向箭头。
首个有效参考/执行配对及每次明确 B 重置后重新建立一次 SE(2) 显示对齐：
`p_ref_display_xy = p_sim0_xy + R(yaw_sim0-yaw_ref0) * (p_ref_xy-p_ref0_xy)`。
根旋转左乘同 yaw，z/roll/pitch/关节不改；该轮保持固定，不因普通丢人会话重设。
对齐只作用于显示，不改模型输入和原始参考。固定视图展示初始点后的相对位移，不能据此推断绝对坐标标定误差。
real `--display_ref` 仍是原始参考单窗口，可鼠标控制，无 sim 四视图。

`--record` 仅 sim：普通960×1080，teacher比较960×1620，25 FPS；RGB在上，机器人在下。
`output/record/<控制>_<视觉>/<YYYY_MMDD_HHMM>[_NN]/record.mp4`；C_full4 目录名 `c_full`，TCN-GRU为`tcn_gru`。
`recording.json` 保存布局、相机、alignment_history；`frames.jsonl` 保存逐帧时间/状态/位置，
`decoder_reference.jsonl` 保留收到的原始参考。按实际时间组合，不做延迟对齐；拥塞可丢显示帧，不是无损推理日志。
不加record仅显示时不启动ffmpeg、不写逐帧文件；显示进程诊断在 `.local/video_runtime/comparison`。

主日志位于 `.local/camera_demo/run_*`、`.local/workstation_runs/`：进程输出、模型身份、状态/事件、控制与视觉指标。
关注 capture→produce/send、estimate age、session/source frame、held、B拒绝/回退原因、校准epoch、fix_yaw、
z修正范数与fallback。区分视觉真实更新率、逻辑30Hz网格和控制50Hz，不把后两者当摄像头帧率。
参考本身抖动先排视觉/重定向；参考稳定而执行抖动再查 B、观测/估计和执行，单凭画面不能直接归因运控。

## 7. 扩展和验证

新增控制：实现 Policy + policy类型配置 + 注册项 + `deploy.models.CONTROL_MODELS` 能力声明；
组合现有环境/生命周期，核对关节名、默认角、PD、动作语义、观测和输出维度，不在多个启动脚本添加版本分支。
新增视觉：实现 VisionBackend + registry惰性项 + CLI名称 + outputs能力 + reset/finish/close；
需要线上新身份则分配新永久协议号，布局变化需新协议版本。

模型/缓存/产物仅放本仓库已有 assets/.local/output 路径；不向 my_data/my_modle 写入。
环境与模型包的可移植清单见 `MODEL_BUNDLE/manifest.json`，AMO等 Git 资产不重复入包。
供应完整性失败先查解压和文件哈希，禁止修改供应文件跳过验证。

主要回归：`test_ufo_c_full4` 对供应例程逐步比对 AHRS/local/修正z/Actor/实际目标；
`test_ufo_heading_{policy,sensor,state,runtime,cli,affinity}` 覆盖航向、标定、时钟、故障、同帧传输及部署；
`test_ufo_yaw_trim`、`test_visual_reset`、`test_ufo_teacher`、`test_ufo_detection_grace`、
`test_sim_recording`、`test_ufo_reference_display` 覆盖补偿、重置、漏检和显示录像。
MuJoCo 与隔离 DDS 入口为 `tests/helpers/ufo_heading_sim.py`、`ufo_heading_dds.py`。
DDS 自动测试只能 lo/domain121/禁用组播，不能连接真机器人。软件/合成/回环通过不代表真机验收。
历史 teacher 固定RGB离线实测约29.9Hz、capture→output P95 54.8ms，仅说明该环境样本性能；
不作为其他GPU、现场相机延迟或机器人动作质量保证。旧V7/V8/TRAM验收记录不再作为当前版本依据。

本次移除V8的回归记录（2026-12-12）：核心回归207项及4个subtest通过；
模型/teacher/yaw/视觉重置/DDS与MuJoCo集成52项通过；M0离线/AMO/本地socket14项通过、
1项因可选运动文件未安装跳过。四个M0+AMO/C_full4的sim/real配置与修改前序列化比对一致。
全注册表导入的基线与修改后均缺可选redis、unitree_cpp，未作为本次清理引入的失败。
未进行本次新版本的真实机器人动作验收。
