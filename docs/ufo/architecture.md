# 架构与扩展

## 原生接口与 Git 基线

以 `70144b3` 的 Controller → Environment/Policy → Pipeline 架构为基准；保留 `03ce983` 的 M0、`26a3919` 的通用渲染、`5f3ba6c` 的工作站 DDS、`257a599` 的 AMO、`dcd782b` 的视觉加速。`40660ce` 同时加入 TCN-GRU 和 V7，因此逐项迁移共享代码，没有整体回退该提交。后续 V8 工作区实现及修复保留；TRAM 已于 2026-12-11 移除。

`Environment.update/get_data → CtrlManager → PolicyWrapper.get_observation/get_pd_target → Environment.step → callbacks`。策略继续实现原生 `Policy`；`DoFAdapter` 按关节名称适配，不在脚本里重新排序。

- `policy/`：M0 Actor/B、V8 冻结 Actor+yaw 动作残差、C_full4 heading-conditioned z 修正。配置分别在机器人专属 `config/g1/policy/`。
- `pipeline/`：M0 保留 `RlPipeline`；AMO 直接基于 `Pipeline`；V8 继承 AMO 并管理标定/估计生命周期；C_full4 复用 V8 生命周期，记录 z 修正指标。`ufo_runtime` 只共享反馈与参考辅助方法，不拥有状态机。
- `estimation/`：独立样本、时钟、重采样和 V8 AHRS；不依赖视觉、控制模型或 DDS 发布器。
- `environment/`：`SensorMujocoEnv` 提供异步原始传感，物理锁外执行渲染。真机 `raw_sensor_stream` 显式启用原始流。
- `video/backends/`：原生 Registry 惰性加载后端适配器；`vision_source` 共用采集/预览，`stream_io` 共用发送资源。后端保留自身的时序、人物丢失及精度策略。
- `deploy/`：统一参数、模型能力、进程管理与报告；现有 scripts 保留薄入口。`run_pipeline.py -c` 仍通过 `ConfigManager` 装配。

## 数据契约

环境四元数为 xyzw；视觉 RZ03 根四元数为 wxyz。z 必须为有限 float32[256]，UFO 范数为 16。RZ02/RZ03 保持原格式、帧号、会话、采集/生成时间；TCN=1、TCN-GRU=3、teacher=5，退休编号 0/2/4 拒绝解码，不重排。标志位 4 表示实时漏检期间复用参考；保留原始 capture_time，produced_time 表示本次复用决定，消费者按此时间检查复用包时效。新发送端与接收端须一起更新；旧接收端会拒绝该新标志。

M0 观测 721 维，历史按特征分组、新到旧排列，先读后写；动作乘 5 后裁剪，再按 effort/kp 缩放。V8 保留 721 维冻结 Actor、725 维残差与 200 Hz FP32 AHRS；只有成功发送的实际目标回写 V8 动作历史。此次不改动 M0 历史与实际限幅之间的既有关系。

`VisionBackend.process(frames, finalize=False)` 产生 `VisionReference`；`reset()` 清理模型时序，`finish()` 完成有限输入，`close()` 释放后端持有资源。部署调用 `run()`，保留各 worker 已验证的完整文件/实时队列和 EOF 行为。实时漏检宽限由共用 worker 实现，后端保留 `VisionReference.held`。

## 添加模型

控制模型：实现 `Policy` 子类及类型配置，用 `policy_registry.add` 和 `@policy_registry.register` 注册；组合现有 Pipeline/环境/控制器配置，在 `deploy.models.CONTROL_MODELS` 添加默认视觉、所需参考字段、资产模块和传感时钟支持等选择信息。已有生命周期能满足需求时无需新增 Pipeline；新生命周期实现原生 Pipeline 接口。

视觉模型：实现 `VisionBackend`，提供 `outputs`、构造、process/reset/close；模型初始化时执行自身必要的加载与接口校验；在 `video.backends` 添加原生惰性注册和 CLI 名称映射。示例：

```python
# backends/new_backend.py
@vision_registry.register
class NewBackend(VisionBackend):
    outputs = frozenset({"z", "root_quaternion"})
    # 实现 process、reset，装配兼容的 worker.run 与资源清理。

# backends/__init__.py
vision_registry.add("NewBackend", ".new_backend")
VISION_BACKENDS["new-model"] = "NewBackend"
```

需要传输新模型身份时在 `VARIANT_IDS` 分配新的永久编号；RZ03 还须声明根参考能力并提供同帧根位置和四元数。未来若 z 维度或数据布局变化，应新增协议版本，不能复用现有 RZ02/RZ03。控制与视觉能力不匹配时在构造硬件环境前拒绝。

## 兼容与迁移

有效 M0/V8/C_full4 的 TCN 系列命令、配置名和模型路径保持兼容。TRAM 前端及其专属参数、标定、缓冲实验入口已删除。M0 默认视觉现在统一为 TCN；V8 默认为 TCN-GRU。V7、Original、MLP 选择明确报错，不静默切换。

| 旧内部接口 | 当前接口 |
| --- | --- |
| V7MujocoEnv / v7_sensor_stream | SensorMujocoEnv / raw_sensor_stream |
| video.v7_estimator 的样本/时钟 | estimation.sensor_stream |
| video.v8_sensor / video.v8_math | estimation.v8_sensor / estimation.v8_math |
| setup_ufo_v7_models.py 的 TCN-GRU 安装 | setup_ufo_tcn_gru_models.py |
| UFO_V7_CONTROL/ESTIMATOR/VISION_CPU | UFO_CONTROL/ESTIMATOR/VISION_CPU |

旧绑核环境变量暂保留兼容读取并记录迁移提示；新变量优先。`UFO_V8_ACTOR_CPU` 保持不变。旧文档合并到本目录，Git 历史保留；仓库外原始 V7 包保留，仓库内仅删除确认属于 V7 的资产与记录。

## C_full4 接入实例

`UfoCFull4Policy` 与 `UfoV8Policy` 共同继承 `UfoHeadingPolicy`，共享观测历史、实际发送回写和 `YawAlignment`；各自加载并计算不同网络。C_full4 的 256 维修正作用于 z，V8 的 29 维残差作用于 Actor 输出，二者不能互换 checkpoint。

配置分布于 `config/g1/policy/g1_ufo_c_full4_policy_cfg.py`、`config/g1/pipeline/g1_ufo_pipeline_cfg.py` 和组合文件 `g1_ufo_video_cfg.py`，复用原生注册表。`deploy.models.CONTROL_MODELS["c-full4"]` 声明默认 TCN-GRU、z/root 能力、配置后缀、资产加载模块和传感时钟支持，两个部署脚本无需增加按版本判断的启动分支。

真机启动已移除独立只读预检、P99 性能准入与 readiness 文件校验。`--sensor-clock` 由工作站启动器直接传入 `run_pipeline.py` 并设置环境，不再从预检报告读取。`UFO_REAL_ROBOT_OK=1`、正常模型加载校验、A/Y/B 标定与运行时反馈/估计检查保留。SSH 路径仍只支持原 M0，不扩展远程 yaw 传输。

## teacher 接入

sim 的 `--display_ref` 由启动器创建独立比较显示进程，复用 `sim_recording` 的 RGB/状态/原始姿态
传输和四视图合成。无 `--record` 时不启动 ffmpeg、不保存逐帧文件；有录制时同一张图送 HighGUI/编码器。
`run_pipeline` 关闭重复的原生 sim 渲染，键盘 Controller 不变。real 保留独立原始参考显示进程。
视觉只以非阻塞数据报发送 Decoder 同帧根姿态/关节；渲染使用独立 MjModel/MjData，仅 `mj_forward`。
显示/编码/文件写入均在独立进程，控制锁内仍只复制状态。
`recording_views` 在首帧和每次明确 B 重置后的首帧建立显示用 SE(2) 基准；轮内保持固定，
原始包与模型输入不变。普通人物丢失会话不重设显示基准。对齐历史与相机参数保存到元数据。

`visual_reset` 是独立本地请求/确认通道，RZ02/RZ03 格式不变。
teacher camera/workstation 子进程通过 `UFO_VISION_RESET_SOCKET` 共享端点；LatentCtrl 非阻塞请求并
按同一编号重试，推理线程重置后幂等确认新会话和截止采集时间。接收端屏蔽确认前/旧采集/旧会话包，
直到有效非 held 新帧可用。AMO 公共外层处理 RESETTING_VISION，完成后注入一次原生 B 状态转换；
V8/C_full4 此时才选择新会话并执行 AHRS 标定。超时回 AMO，取消/停止不允许迟到确认自动启动。

`TeacherBackend` 惰性注册，声明 z/root_position/root_quaternion，协议编号为 5；
M0、V8、C_full4 通过同一能力检查，普通/加速 worker 共用采集、预览、录制、丢人与发送。

参考 `robojudo_ly@d13ec2762c1784cbaec9ac9781077c97ffe2536c` 的实时视觉时序：
50 帧向左窗口、首帧填充、跳帧保持旧特征、每 4 个逻辑帧记忆上下文，只使用当前以前的上下文。
本仓库保持每个处理帧都检测人物，不采用示例的每三帧检测及持续保持旧检测框。

`TeacherDecoderB` 只加载原包 Decoder 权重，不加载 contact 网络或导入接触/IK 后处理。
每次仅解码最新 u；在 30Hz 网格上保存最近 50 个已预测原始姿态，跳帧保持上次姿态。
StateAdapter 按原 B 契约做关节映射、FK 和速度处理；B 仅编码最新帧得到 z，
同帧原始骨盆根姿态用于 RZ03。首帧填充历史，复位同时清空 TCAM 和姿态历史。
没有未来窗口或额外播放缓冲，不重新推理过去的姿态。

示例仓库的 Actor 接收 u，不接收 UFO z；其躯干 yaw、TCP 协议和 SuperMimic 控制策略不移植。
本适配继续使用现有 Policy/Pipeline、骨盆 yaw 对齐和 RZ02/RZ03 协议。
原包完整视频教师包含未来上下文与姿态后处理，本实时模式与之不等价。

`VisionBackend.reference_max_age_s` 为 teacher 保持 0.5 秒，应用于 LatentCtrl 年龄/断流和
heading Pipeline 视觉超时；不修改 capture_time。TCN/TCN-GRU、机器人反馈和 AHRS 阈值保持不变。
更多计算契约及性能见 [模型说明](models-camera.md#teacher实时-decoder--b不使用接触)。
