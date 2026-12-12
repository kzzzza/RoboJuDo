# 模型、相机与加速

## M0 与共享模型资产

原始 M0 Actor/B ONNX 放在 `assets/models/g1/ufo_m0/`，由同目录元数据与哈希清单核对。运动文件通过 `UfoM0Motion` 进行 LAFAN/G1 名称映射；模型默认角、增益、缩放和历史不变。

TCN/TCN-GRU 共用 `.local/rgb_bfm/original_pipeline` 的检测、HMR2、TCAM 资产。目录名称是交付包结构，不表示仍开放 Original 视觉接口。不可因该名称删除共享文件或修改供应包源码。

## C_full4 selected16000 资产与计算契约

```bash
.venv/bin/python scripts/setup_ufo_c_full4.py \
  --package /home/kz/下载/C_full4_selected16000_source.zip
```

安装到 `.local/ufo_c_full4/`，核验固定清单及所有文件 SHA-256，不修改供应源码。安装器复制本机已有且哈希一致的冻结 Actor；另一台机器可通过 `--actor /path/to/ufo_policy.onnx` 提供。不同内容的已有文件不会被覆盖。原包不包含 Actor/B 权重，视觉 B 继续使用原部署共享资产。

- 原 ZIP SHA-256：`0b27fa9ca235abb4f9c3586b06000bdd174bb8604f5de5e30356514e0913190e`。
- `best.pt` SHA-256：`d67eda4c55b1c06fcb9e818d0a1ef3e0a98f5fd914ea663c00ff93e8cfcec4b7`。只接受这一 selected16000 契约；未来不同训练权重需单独验证，不能作为 V8 residual 文件替换。
- Actor SHA-256：`2f9b19917f6d432b1ab62ec8eacd88704eda23b898ce7a8d7ef7968a3b4f9d74`，与现有冻结 Actor 一致。
- checkpoint 包含训练优化器、WM、RNG 等状态，部署只使用 correction 权重。通过 `weights_only=True` 及固定 NumPy RNG 容器白名单读取，不加载任意 pickle 类，不运行在线 WM。
- 输入为 local465、原始 z256、四维 yaw 编码；后者为 `sin/cos(command-estimate)` 和 `sin/cos(command)`。MLP 为 725→256→256→256、ELU。`u=z+MLP(...)`，按原 z 范数归一化；`norm(u)<1e-6` 时返回原 z。有效视觉 z 范数为 16。
- 冻结 Actor 输入为 `[local465, corrected_z256]`，输出 29 维。最终目标为 `5*clip(raw,-1,1)*pd_scale+pd_offset`；按供应表核对关节、默认角、kp/kd 和缩放。现有 G1 驱动反馈为关节坐标，本接入 encoder_bias=0；不额外插入未测量的编码器偏置。
- 与 V8 相同的 200 Hz AHRS、50 Hz 控制、B 时刻相对 yaw、四帧历史、先读取再入历史和成功发送目标回写。只改变控制模型计算，检查阈值、状态转换、相机外参算法不变。
- 作者示例额外执行一次未修正 Actor，用于报告 effective_action_delta；部署只执行实际需要的 corrected-z Actor，不把这个诊断差值再次加到动作上。记录 `correction_space=z`、`z_correction_l2`、`corrected_z_norm`、`correction_fallback_count`、yaw、模型哈希。

供应包的验证范围是 CPU 合成传感数值对照，包内还标注新选中模型的真实传感/物理验收待完成。不要把来源验证报告视为本站真机验收。

## 模型与安装

在仓库根目录运行，复用现有 `.venv` 和 `.venv-video`，不修改基础 Conda 环境：

```bash
PYTHONPATH=. .venv/bin/python scripts/setup_ufo_v8_models.py \
  --package /home/kz/下载/ufo-ac-abc.zip
```

安装目标为项目 `.local/ufo_v8/`。安装器校验包内 55 个文件 SHA256，启动时再次校验源码、契约和权重；已有目录只验证，不覆盖。原 ZIP 保持只读。此次接入使用的 ZIP SHA256 为 `03663074cf4db35ade934ece776f99307cc7cefbf4506fcbf7d8b4434723f738`。

包内提供 `abc.pt`、`A24.pt`、`A36.pt`、`A48.pt`、`A60.pt`、`Afull.pt`、`C32.pt`、`C64.pt`。默认采用包内示例使用的 **C64**，这不表示它已被证明优于其他模型。切换模型用完整或相对文件路径：

```text
--policy-path .local/ufo_v8/models/A24.pt
```

同格式的外部 checkpoint 也可指定；必须与冻结 Actor/Backward 哈希、残差输入输出、权重形状和有限值校验一致。`.pt` 是安全加载的 state_dict checkpoint，不能作为 TorchScript 直接加载。模型切换时仍由策略加载器检查接口与权重；真机不再要求预检准入文件。

TCN-GRU 使用独立安装入口，见下文。

所有依赖、模型、缓存和验证产物留在项目目录；不向 `my_data`、`my_models`、`my_modle` 或原 ZIP 所在目录新建文件。


## TCN-GRU 独立安装

```bash
PYTHONPATH=. .venv/bin/python scripts/setup_ufo_tcn_gru_models.py \
  --tcn-gru-package /home/kz/my_modle/causal_tcn_gru_20261114.zip
```

安装至 `.local/ufo_tcn_gru/`，校验源码清单和权重，记录原始包哈希；已有安装拒绝覆盖。RootHead 保持 FP32，14 帧 TCN 历史和 GRU 状态只消费新增 u，人物/会话变化时复位。

## TCN 视觉加速

CUDA 相机 `--vision-profile auto` 使用已验证的低延迟路径；`legacy` 为对照，文件回放/CPU 保留原路径。头部和 TCAM 的数学及上下文更新频率不因本次重构变化。

```bash
bash scripts/setup_ufo_vision_accel.sh
PYTHONPATH=. .venv-video/bin/python scripts/prepare_ufo_vision_accel.py --device cuda:0
PYTHONPATH=. .venv-video/bin/python scripts/validate_ufo_vision_accel.py --device cuda:0
```

缓存为 `.local/vision_accel`，由 manifest 校验；`--hmr-backend`、`--detector-backend`、`--vision-profile` 在各入口统一传递。指标须区分真实视觉更新率、窗口内部逻辑输出和控制读取率。原始包、SDK、安装环境留在项目内，基础 Conda 环境不改动。

## 实时人物漏检宽限

TCN 与 TCN-GRU 的普通/加速实时路径都按实际检测帧计数：连续第 1～9 帧未检出人物时复用最后一次有效输出，第 10 帧发送人物丢失通知并复位时序与会话。没有有效参考时不生成替代动作；检测恢复时清零计数。第 10 帧前恢复则沿用已有历史，第 10 帧后恢复需重新积累窗口；带 AMO 的控制仍需按 B 重新跟随。

复用 z 和根姿态保持同源，保留原始采集时间、源帧号，以 `held=true` 显式标记，并用递增序号/样本时间表示当前输出时刻。复用包的时效以产生本次复用决定的时间衡量，断流仍由接收超时和 Pipeline 时效检查处理。未漏检的真实参考继续使用采集时间检查。EOF、R2、AHRS 和机器人反馈故障不会获得此宽限。

控制日志中的 `capture_to_pd_s` 继续反映原始数据年龄，`held` 标记可区分复用；视觉统计增加 `detection_misses`、`held_references`、`person_loss_frames`。有效推理延迟统计不混入复用参考。仅实时路径应用宽限，完整视频处理算法不变。

## teacher 参考动作可视化

`--display_ref` 仅用于 teacher。sim 实时窗口和录像共用 RGB + 参考/执行跟随 + 参考/执行固定四视图。
参考按 Decoder XML 和关节名称渲染骨盆位置、wxyz 四元数及 29 个关节，仅 `mj_forward`，
不执行动力学或添加 IK/滤波。sim 的显示坐标应用下述 yaw/XY 对齐；real 原始参考窗口保持原始坐标。

FRESH 为新参考，HELD 为漏检时复用，LOST 为失效后保留最后姿态供观察，
ENDED 为输入结束；超过 0.5s 未更新的 FRESH/HELD 显示 STALE。这个显示阈值不改变控制检查。
age 始终来自原采集时间，复用不伪装成新动作。窗口可在按 B 前观察，关闭窗口不停止推理或控制。
sim 比较视角由程序统一管理，与录像相同；仅 real 原始参考窗口支持鼠标拖动/滚轮。

sim 的 `--display_ref` 显示、`--record --display_ref` 同时录制 RGB 和四个机器人视图：参考/执行的跟随视图，以及
参考/执行的固定俯视视图。跟随只平移相机，不跟着机器人转向，且不显示地面网格。
固定相机的位置/朝向不动；两边共用同一视场角（初始 45°，按几何包围范围扩大），以相同比例
保留初始点和当前机器人；不使用移动相机重新居中的方式隐藏位移。网格通常为 0.5m，
极端位移时增大间距并标在画面上；橙色 START 十字与箭头固定在仿真初始位置/航向。

录像收到第一份仿真状态与第一份有效 Decoder 参考后，建立一次固定的平面旋转/平移：
`p_display_xy = p_sim_initial_xy + R(yaw_sim_initial - yaw_ref_initial) * (p_ref_xy - p_ref_initial_xy)`。
根四元数左乘相同 yaw 旋转；高度、roll/pitch 和全部关节保持原值。
不是硬编码转 90°；每次明确 B 重置的首帧重新对齐并更新 START/固定相机，
该轮内不会随后续转身或普通会话切换重新对齐。`alignment_history` 记录重置编号和基准。
该变换不用于模型/控制，
独立原始参考窗口也不应用此变换。两边固定视图展示的是各自初始点之后的位移，
无法从中推断原始相机坐标与仿真坐标之间的绝对平移误差。

录像按实际时间拼接，不做延迟对齐。
`decoder_reference.jsonl` 保存录制进程收到的原始参考包，`frames.jsonl` 保存每个录像帧使用的参考时间及状态、显示位置、仿真位置和固定视场角。
`recording.json` 保存初始对齐来源帧/会话、旋转角、原点和固定相机参数。
拥塞时显示/录像可丢帧，因此它不是无损推理日志。
若参考已抖动，应先检查视觉/重定向；若参考稳定而执行抖动，应继续检查 B 输出、
观测估计、控制策略与执行链路，不能仅靠这个窗口将原因直接归于运控。

## teacher 的 B 重置与新帧准入

本地 camera/workstation 启动器为 teacher 启用独立重置端点。A→Y→B 控制链路收到 B 的上升沿后，
先停止使用 UFO 参考并切到 AMO，进入 RESETTING_VISION；不是在键盘窗口另绑一套 B 监听，
因此真机手柄和仿真键盘走相同逻辑。视觉推理线程在下一次预处理前清空 TCAM 样本/上下文、
Decoder→B 姿态/速度历史、root/held 缓存和人物检测跟踪状态，生成新会话并确认。
重置前采集的待处理帧直接丢弃；新窗口只用重置后第一张有效图像填充。
控制端按请求编号、确认的会话及采集时间过滤旧包，不能用 held、失效或 EOF 包完成等待。
等待与原有视觉时效检查均通过后才启动原有 B 标定。5s 超时回 AMO，不产生硬件故障锁。
Y/X 取消、R2 优先；无新帧或确认丢失时不会沿用旧参考进入 UFO。

当前自动 B 重置用于 teacher 的 M0+AMO/V8/C_full4 本地实时 A/Y/B 部署；文件回放、SSH、
M0 无 AMO 的 R/站姿流程及 TCN/TCN-GRU 保持原行为。显示与录像只在明确 B 重置后重新建立基准，
不会因普通十帧漏检恢复把位移差异清零。控制日志记录 `visual_reset_id`，视觉日志记录请求与新会话。

## teacher：实时 Decoder + B（不使用接触）

本机模型位于 `.local/rgb_bfm/original_pipeline/`：

| 资产 | SHA-256 |
| --- | --- |
| `models/g1_decoder_contact.pt` | `d560242e585d54d6f29c894104a83e4595f6721574469305be5be7b658ae1899` |
| `models/ufo_g1/backward_encoder.onnx` | `4e79c623773cd9da38a3b8c91bd9799fe8dc5804ece51682f223b33bcbbaaa19` |

仍验证供应包 210 个文件，只实例化并加载 checkpoint 中的 `decoder_state_dict`。
文件名包含 contact，但运行时不加载接触网络、不做接触预测、姿态滤波、IK、落地或非穿地修正；
此前 teacher 的接触后处理与编译 FK 路径已从当前实现删除。

参考本机 `robojudo_ly` 的 `scripts/run_rgb2sm_vision.py`（提交
`d13ec2762c1784cbaec9ac9781077c97ffe2536c`）：使用最近 50 个 30Hz 逻辑样本、仅过去的 TCAM 上下文，
每 4 个逻辑样本更新上下文，跳帧保持旧特征；首帧向左填充窗口，不等待 50 帧。
只解码最新 u 得到根位置、6D 根旋转和 29 关节角。

示例仓库把 u 直接交给 RGB2SuperMimic Actor，并用躯干 yaw 初始化对齐，没有 UFO B 接口。
本仓库为兼容 M0/V8/C_full4，使用以下链路：

`RGB → 检测/HMR2 → TCAM → 最新帧 Decoder → 原始姿态历史 → StateAdapter → B → z`

保留最近 50 个逻辑时刻的**过去实际预测**，跳帧时保持上次姿态，首帧姿态填充初始历史；
不会用当前 TCAM 窗口重新解码、更改过去的预测。原始姿态送入既有 StateAdapter，保留其
关节名称映射、FK、速度差分及速度平滑约定，生成 64 维 state 和 463 维 privileged_state。
这项 B 输入处理与已移除的姿态/接触后处理不同，仍是 UFO 网络契约的一部分。
z 为 float32[256]、范数 16；根参考为同帧原始**骨盆**位置及 wxyz 四元数。
V8/C_full4 保留 B 键相对 yaw 标定，不采用示例仓库的躯干 yaw 控制规则。

`--variant teacher` 继续支持 sim/工作站 real；默认视觉选择、相机参数、检测框、录像与十帧漏检规则不变。
`low-latency` 使用现有 HMR2/TCAM 加速；`legacy` 使用普通特征模型。
Decoder 保持 FP32，B 为单线程 ONNX CPU；两条路径使用相同的因果时序和 Decoder/B。
不复制示例仓库的 YOLO11s、SuperMimic Actor、TCP 协议或固定播放延迟，不需要 TRAM 标定。

保持 teacher 现有的 500ms 视觉时效预算，采集时间不修改。
无接触版本本机固定全身 RGB 测试约 29.9Hz，240 帧均产生输出，无采集丢帧；
采集到输出 P95 54.8ms，输出间隔 P95 34.7ms。该数据不代表现场相机、机械响应或抖动验收。
启动日志应显示 `Teacher realtime: Decoder -> raw state -> B; contact/IK disabled`。
指标记录 `teacher_algorithm=causal-latest-decoder-raw-state-B`，contact/IK 均为 false。

这是用户要求的实时原始姿态模式，z 数值会与此前经过姿态滤波/接触 IK 的 teacher 不同，
也不等同于供应包完整视频离线教师。动作质量需要重新现场观察。
