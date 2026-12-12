# RoboJuDo 项目说明（供后续模型部署任务使用）

## 定位与入口

- 本仓库把 Controller（输入/动作指令）、Environment（仿真或真机反馈与执行）、Policy（观测构造与模型推理）装配成 Pipeline，用于人形机器人 sim2sim 和 sim2real。主要支持 Unitree G1、H1；以实际注册的配置与实现为准，不要仅凭 README 的支持矩阵判断某模型可运行。
- 在本文件所在目录运行 `python scripts/run_pipeline.py -c <配置名>`；省略 `-c` 时使用 `g1`。ProtoMotions tracker 使用 `python scripts/run_tracker_pipeline.py -c g1_protomotions_tracker --motion-path <运动文件>`，该入口另支持 `--onnx-path`、`--motion-index`。
- `scripts/run_pipeline.py` 通过 `ConfigManager` 从 `cfg_registry` 取得配置，再按 `cfg.pipeline_type` 创建 Pipeline；仿真直接循环 `step()`，真机先 `prepare()`。除 `run_fullspeed=True` 外，外层按策略频率对应的 `dt` 限速。配置是 Pydantic 类，主要定义在 `robojudo/config/g1/g1_cfg.py`、`g1_loco_mimic_cfg.py`、`g1_custom_cfg.py` 及对应的 `h1/` 文件；模块导入时注册到 `cfg_registry`。

## 一次控制循环的数据流

`Environment.update()` → `Environment.get_data()` → `CtrlManager.get_ctrl_data(env_data)` → `PolicyWrapper.get_observation(env_data, ctrl_data)` → `PolicyWrapper.get_pd_target(obs)` → `Environment.step(pd_target, hand_pose)` → Pipeline、Controller、Policy 的 `post_step_callback`。

- `env_data` 是 `box.Box`，由 `robojudo/environment/base_env.py` 生成，含 `dof_pos`、`dof_vel`、`base_quat`、`base_ang_vel` 等；位置、线速度、躯干姿态和 `fk_info` 是可选的，取决于环境与里程计/FK 配置。关节角单位为弧度，`base_quat` 采用 `[x,y,z,w]`。
- `ctrl_data` 由 `robojudo/controller/ctrl_manager.py` 聚合，结构为 `{控制器类型名: 该控制器数据, "COMMANDS": [触发命令...]}`。控制器按配置列表顺序执行；`ControllerHook` 还能读取先前控制器的数据和 `env_data`。同一 `ctrl_type` 重复配置会被跳过。键盘、手柄、机器人遥控器、运动库及 Redis 都通过此接口进入策略；策略类负责解释各自需要的字段。
- `Policy.get_observation()` 构造模型输入并返回 `(obs, extras)`；`get_action()` 推理；`PolicyWrapper` 将动作加上策略默认关节姿态，形成绝对关节 PD 目标。`extras` 可携带 `hand_pose` 和 `CALLBACK`（例如 `[MOTION_DONE]`）。Pipeline 消费 `ctrl_data["COMMANDS"]`，处理关机、仿真重生、运动复位/淡入淡出及策略切换，然后将命令传给控制器和策略回调。
- `PolicyWrapper` 用 `DoFAdapter` 按**关节名称**把环境位置/速度重排到策略观测顺序，再把策略动作重排到环境顺序；环境未被策略控制的关节以环境默认姿态填充。`Environment.update_dof_cfg(override_cfg=policy.cfg_action_dof)` 将策略的 PD 增益等按关节名合并到环境配置。新增模型时必须核对 `obs_dof`、`action_dof`、环境关节名、输出维度和默认姿态。
- 常规 `RlPipeline` 在初始化后进行 10 次 `dry_run` 自检：会读取控制器并执行策略推理，但不调用 `env.step`。`RlMultiPolicyPipeline` 用 `PolicyManager` 做延迟切换；`RlLocoMimicPipeline` 在 locomotion 与 mimic 策略间做关节目标插值。切换时会复位环境并更新对应的关节 PD 配置。

## 模型如何加载

- 策略配置 `PolicyCfg.policy_type` 选择注册的策略类，`policy_file` 解析模型路径；资产根目录由 `robojudo/config/global_path.py` 指向 `assets/`。策略代码位于 `robojudo/policy/`，机器人专用配置位于 `robojudo/config/{g1,h1}/policy/`。运行时由 `PolicyWrapper` 根据 `policy_type` 实例化策略。
- `disable_autoload=False` 的策略在 `Policy.__init__` 中调用 `torch.jit.load(policy_file, map_location=device)`；默认 `get_action()` 使用 Torch 推理，并按 `action_beta`、`action_clip`、`action_scale` 处理输出。Unitree、Smooth、H2H、AMO、TWIST 走此路径；AMO 还单独加载 adapter TorchScript 和归一化统计文件。不能把任意 `.pt` checkpoint 直接当作 TorchScript 使用。
- `disable_autoload=True` 的策略自行加载 ONNX：BeyondMimic、ASAP mimic/locomotion、KungfuBot2 和 ProtoMotions tracker 使用 `onnxruntime.InferenceSession`，各类自行构造输入/处理输出。BeyondMimic 可从 ONNX model metadata 读取关节名、默认姿态、增益及动作缩放；ProtoMotions 从同名 `.yaml` 读取关节/控制元数据，并另加载 `motion_path` 指定的运动文件，模型输出为绝对 PD 目标。新增 ONNX 模型须确认元数据、输入输出名称/形状及对应策略类的预处理约定。
- 路径约定见 `robojudo/policy/policy_cfgs.py`：Unitree/Smooth/H2H/TWIST 通常在 `assets/models/<robot>/<family>/<policy_name>.pt`；BeyondMimic 在 `.../beyondmimic/<policy_name>.onnx`；ASAP mimic 在 `.../asap/mimic/<policy_name>/<relative_path>`，locomotion 在 `.../asap/dec_loco/<policy_name>/<relative_path>`；KungfuBot2 在 `.../kungfubot2/<policy_name>.onnx`。ProtoMotions 路径由专用配置的 `onnx_name` 或 `onnx_path` 给出。
- `assets/models/` 下存在部分预置文件，但是否能运行要逐一核对配置引用、运动文件、可选子模块及依赖。HugWBC/GMT 虽有权重，当前 `robojudo/policy/__init__.py` 未注册相应策略类，不能仅凭权重文件直接运行。

## 模块间及外部通信

- Pipeline 内部主要是同步 Python 对象/`Box` 传值，不依赖消息总线。MuJoCo 环境读取 `qpos/qvel`，按策略给出的 PD 目标计算 `(target-pos)*kp - vel*kd`，每个策略周期执行 `sim_decimation` 个 MuJoCo 步；仿真 XML 路径由环境配置选择。
- 真机环境是 `UnitreeEnv`（`unitree_sdk2py`，DDS 的 lowstate/sportstate 订阅及 lowcmd 发布）或 `UnitreeCppEnv`（`unitree_cpp.UnitreeController` 的状态读取与 `step` 命令）。`UnitreeCtrl` 借环境的 `RemoteControllerHandler` 接收无线遥控数据。`net_if`、消息类型、`joint2motor_idx`、里程计、控制周期和手部设置都在真机环境配置中。
- `g1_twist` 示例默认使用 `TwistRedisCtrl`：后台线程从配置的 Redis key（G1 默认 `action_mimic_g1`）读取 JSON 数组，作为 `ctrl_data["TwistRedisCtrl"]["action_mimic"]` 交给 `TwistPolicy`；也可在配置中换成内置 `MotionTwistCtrl`。运动控制器通常从 `assets/motions/` 加载轨迹，再以控制器数据传给对应策略。

## 后续添加/测试模型的操作顺序

1. 先确定机器人、环境（MuJoCo/真机）、模型格式、控制频率、关节顺序、观测结构、输出语义和所需动作/运动源。阅读目标策略实现和对应 `*PolicyCfg`，不要只改模型文件名。
2. 将模型及需要的元数据/轨迹放到 `assets/models/`、`assets/motions/` 的约定位置，或给配置提供明确路径。必要时新建 `Policy` 子类与策略配置，在 `robojudo/policy/__init__.py` 注册；新控制器/环境也需在相应包的 `__init__.py` 注册。
3. 在 `robojudo/config/g1/` 或 `h1/` 定义带 `@cfg_registry.register` 的完整 Pipeline 配置，并确保该模块被对应包 `__init__.py` 导入。选择匹配的 `env`、`ctrl`、`policy`/`policies`。`robojudo/config/config_factory.py` 标为 TODO，不是当前 CLI 的主要配置路径。
4. 先做配置、文件存在性和输入输出维度检查，再在 MuJoCo 跑 sim2sim；重点检查关节名映射、默认姿态、PD 增益、动作缩放、频率及命令来源。`tests/test_full_imports.py` 只验证已注册模块能否导入，不证明模型能安全运行。
5. 真机配置（如 `g1_real`、`h1_real`）需单独核对 SDK、网卡 `net_if`、电机索引和里程计；确认急停映射与 `do_safety_check`，完成仿真验证后再运行。仓库默认配置的真机运行会在入口中调用 `prepare()`，使关节渐进到初始姿态；不要绕过此流程。

关键参考：`README.md`、`docs/policy.md`、`docs/controller.md`、`docs/environment.md`、`docs/unitree_setup.md`。当文档与代码不一致时，以当前代码和所选配置为准。

## UFO 扩展与维护

- 当前主控制为 M0、C_full4 selected16000；AMO 为辅助站立/回退。视觉为 TCN、TCN-GRU、teacher。规范与命令统一见 `docs/ufo/README.md`，模型扩展见 `docs/ufo/architecture.md`。
- 保持原生 Policy/PolicyWrapper/Controller/Environment/Pipeline 接口及关节名称映射。配置按机器人专属 policy/env/pipeline 分层；部署文件只装配组件。
- `UfoHeadingPipeline` 直接继承 `UfoAmoPipeline`；后者直接基于 Pipeline。公共反馈/参考辅助方法在 `ufo_runtime`，AHRS 和原始传感契约在 `robojudo/estimation`，不依赖视觉模型。
- 视觉后端使用原生 Registry 惰性加载，各实现通过 outputs 声明能力。部署入口共用 `robojudo/deploy`；不要重新在多个脚本堆积版本分支。
- RZ02/RZ03 的 TCN=1、TCN-GRU=3、teacher=5 保持稳定；退休编号 0/2/4 不可复用。C_full4 要求同帧 z/root，SSH 仍仅为 M0 z 链路。
- M0 历史按新到旧、先读后写。C_full4 成功发送的实际目标才回写动作历史。检查阈值与状态转换不可在结构重构中隐式改变。
- SensorMujocoEnv 使用独立渲染 MjData，短锁复制状态、锁外 GL/录像；不能持物理锁等待窗口。公共渲染仍是 MujocoEnv 的功能。
- 模型、缓存、输出留在本仓库 `.local/` 或已有 assets 路径；不向 my_data/my_modle 新建文件，不修改供应包源码与哈希。original_pipeline 中仍有共享特征模型和 B，不可按旧接口名称整目录删除。
- 用户指定的 sim `--record` 录像例外：保存到本仓库 `output/record/<控制模型>_<视觉模型>/<时间戳>/`，不提交 Git。RGB 在上、独立状态渲染的机器人在下，保留真实时间延迟。录制进程独立于控制；物理锁内只复制状态，不渲染、编码或等待 IPC。
- teacher sim `--display_ref` 使用独立 RGB+参考/执行跟随/固定四视图窗口，复用录像合成，替代原生 sim 单视图；无 `--record` 不编码。real 保留原始参考窗口。参考仅 `mj_forward`，不经过 B、IK 或控制策略。
  首帧和每次 B 重置后建立显示用 yaw/XY 基准，固定视图共享 FOV/网格/START，跟随无网格；保存未变换的原始参考与对齐历史。
- teacher 本地 M0+AMO/C_full4 的 B 操作先进入 RESETTING_VISION，在 AMO 中等待视觉清空 TCAM/姿态/检测缓存并确认新会话；只接受重置后新采集的非 held 有效帧，再启动原标定。5s 超时回 AMO，Y/X 取消、R2 优先；无 SSH/文件/M0 无 AMO 流程的自动重置扩展。
- 验证优先单元、离线模型、MuJoCo；DDS 测试只能强制 lo/domain 121/禁用组播。软件通过不代表真机站稳或持续动作通过。

- C_full4 CLI 为 `--policy-version c-full4`，配置后缀 `_c_full4`。它用 725 维输入修正 z、按原 z 范数归一化后运行冻结 Actor，不使用动作残差。`UfoHeadingPolicy` 共用历史/yaw，`UfoCFull4Pipeline` 继承 UfoHeadingPipeline 的 AHRS 生命周期；真机不再执行独立启动预检或读取 readiness 文件；`--sensor-clock` 显式传入运行环境，授权和运行时检查保留。供应源码及 best.pt 保持哈希不变。

- TCN/TCN-GRU 实时人物漏检：前 9 帧复用最后有效 z/root，第 10 帧报告丢人并复位；检测恢复清零。held 包保留原采集时间，按本次生成时间检查时效；不能修改普通参考时间戳来绕过超时。

- teacher 参考 robojudo_ly 的因果实时前端，只加载原包 Decoder，最新 u → 原始姿态历史 → StateAdapter(64+463) → B，不加载 contact 或运行姿态滤波/IK。50 帧首帧填充，跳帧保持旧特征/旧姿态，仅记忆过去上下文；输出同帧骨盆 z/root。B 的 FK/速度契约保留，不移植示例的 SuperMimic Actor 或躯干 yaw。teacher 的 500ms 视觉预算不变，保留真实采集时间；传感器/AHRS 阈值不变。
