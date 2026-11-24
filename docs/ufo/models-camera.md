# 模型、相机与加速

## M0 与共享模型资产

原始 M0 Actor/B ONNX 放在 `assets/models/g1/ufo_m0/`，由同目录元数据与哈希清单核对。运动文件通过 `UfoM0Motion` 进行 LAFAN/G1 名称映射；模型默认角、增益、缩放和历史不变。

TCN/TCN-GRU 共用 `.local/rgb_bfm/original_pipeline` 的检测、HMR2、TCAM 资产；TRAM 的 B 默认也在这个共享目录。目录名称是交付包结构，不表示仍开放 Original 视觉接口。不可因该名称删除共享文件或修改供应包源码。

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

同格式的外部 checkpoint 也可指定；必须与冻结 Actor/Backward 哈希、残差输入输出、权重形状和有限值校验一致。`.pt` 是安全加载的 state_dict checkpoint，不能作为 TorchScript 直接加载。模型或路径变化后需重新执行对应模型的真机只读预检。

TCN-GRU 使用独立安装入口，见下文。

所有依赖、模型、缓存和验证产物留在项目目录；不向 `my_data`、`my_models`、`my_modle` 或原 ZIP 所在目录新建文件。


## TCN-GRU 独立安装

```bash
PYTHONPATH=. .venv/bin/python scripts/setup_ufo_tcn_gru_models.py \
  --tcn-gru-package /home/kz/my_modle/causal_tcn_gru_20261114.zip
```

安装至 `.local/ufo_tcn_gru/`，校验源码清单和权重，记录原始包哈希；已有安装拒绝覆盖。RootHead 保持 FP32，14 帧 TCN 历史和 GRU 状态只消费新增 u，人物/会话变化时复位。

## 固定相机免手工标定

M0 相机仿真在已开始跟随后遇到视觉参考过期时，停止策略推理并沿用 5 秒回站姿流程，等待有效参考恢复后清空策略历史再继续；人物丢失同样处理。重复中断每次重新计满回站姿时间。文件正常结束仍结束跟随，真机状态机及时效阈值不受此仿真恢复逻辑影响。

`--variant tram --tram-extrinsics auto-fixed` 可用于固定的 OpenCV 摄像头、k4a RGB 或固定机位录像，不需要 `--tram-calibration`、IMU、深度或手工填写相机高度。该选项显式启用近似初始化，不能同时提供标定文件；默认模式仍为 `static`，已有命令不变。

- 内参沿用供应 ViMo 的缺省估计：`f=sqrt(width²+height²)`、主点为画面中心，以旋转后的实际 RGB 尺寸为准，不做镜头去畸变。
- 启动时相机固定、全身入镜，人物双脚落地并自然直立几秒。16 帧 ViMo 窗口建立后收集 15 个有效预测，以平均骨盆竖直轴估计地面法线，用相同变换下初始脚底最低高度的中位数估计相机高度。初始化完成前不输出动作参考；日志打印 `TRAM auto-fixed initialized`。
- 这是部署层新增的“初始人物直立”假设，不是供应模型额外预测了重力，也没有接入离线 SPEC/ZoeDepth/SLAM。初始弯腰、腾空或脚被遮挡会造成误差，单目尺度与镜头误差仍保留。仅相机固定不能验证这个假设；本模式不会声称自动判定了站姿正确。
- 初始化后外参固定，不再随人物弯腰、下蹲或跳跃更新。人物丢失会清空动作历史；未完成的标定样本也清空，已完成外参保留。移动相机后重启程序，再从直立状态初始化。
- 水平原点与航向是参考坐标约定，不是机器人绝对位置测量。`vision_metrics.json` 中 `auto_calibration` 记录方法、完成状态、估计内外参及图像尺寸。完整视频实验入口也可显式传 `--tram-extrinsics auto-fixed`，录像开头应满足上述假设。

## 安装和固定机位标定

在 RoboJuDo 目录安装。安装器只解包并验证在线路径所需的资源，离线相机估计附包留在原 ZIP 内。

```bash
.venv/bin/python scripts/setup_ufo_tram.py \
  --package "$HOME/下载/tram-vision-full-20261015_231039_g1.zip"
```

默认资产目录为 `.local/ufo_tram`。UFO B 优先使用原 M0 的 `backward_encoder.onnx`，也可传 `--tram-b-model` 指定同 SHA-256 的副本。已经配置好 `.venv-video` 的另一台机器可补装这些依赖：

```bash
mkdir -p .local/cache/pip .local/setup
PIP_CACHE_DIR="$PWD/.local/cache/pip" TMPDIR="$PWD/.local/setup" \
  .venv-video/bin/python -m pip install --no-deps --no-build-isolation \
  yacs==0.1.8 smplx==0.1.28 chumpy==0.70 scikit-image==0.25.2 tifffile==2025.5.10 lazy-loader==0.4
```

使用 `static` 或 `online-fixed` 时，为固定机位提供 `--tram-calibration /绝对路径/camera.npz`。必需字段是 `img_focal`（像素，标量）、`img_center`（像素 `[cx, cy]`）、`world_cam_R`（3×3 正旋转矩阵）和 `world_cam_T`（3 维，米）。外参满足 `world_yup = world_cam_R @ camera_xyz + world_cam_T`，前端转换到 G1 的 Z 向上坐标系。建议提供 `image_size=[width,height]` 以检查尺寸。标定应与进入模型的 RGB 分辨率和旋转一致。例如设置 `--camera-rotate 90` 时，应使用旋转后坐标的标定。录像验收用的 `offline-only-camera.npz` 是测试夹具，仅用于软件链路验收。

带镜头畸变的相机可同时提供 `raw_camera_matrix`（3×3）和 `distortion_coefficients`（OpenCV 顺序），并提供 `image_size`。前端在检测、裁剪和预览之前将原始 RGB 去畸变到 `img_focal/img_center` 定义的针孔网格；不含这两个字段的旧标定不做图像变换。

本机固定 k4a 0 的标定在 `.local/tram_calibration/k4a0_fixed_20261119/camera.npz`：序列号 `000108514512`、1280×720、旋转 0°，出厂内参和畸变、静止 IMU 重力方向、用户估计 RGB 光心离地约 1.00 m（尚未精确测量）。世界原点在相机垂直下方地面，朝向由相机光轴确定，并非测量得到的机器人航向。黑色地垫深度点不足，未采用地面拟合结果；高度精度仍待实测确认。对应报告为同目录 `calibration_report.json`；移动相机或改变高度、朝向后须重新标定。

固定 k4a 可加 `--tram-extrinsics online-fixed` 启用在线估计。`--tram-calibration` 仍提供内参和初始世界坐标；默认 `static` 保留固定外参模式。在线模式仅支持实时 k4a、720p、旋转 0°，同时核对相机序列号（标定中有记录时）与出厂内参。

- 每张 RGB 附带独立的外参快照。IMU 按设备时间选取该图像之前 250 ms 内的样本；后到的样本不会提前用于旧图像。重力方向经约 2 秒时间常数平滑，人体和足底转换使用相同图像的外参。最新帧队列跳帧时也保留这项配对。
- 约 2 Hz 检查同次采集的深度地面点：足够的点数和水平覆盖、与重力方向一致、厘米级平面残差、接近初始高度并连续三次一致后，才缓慢更新高度。地面深度不足时保留初始或最近可靠高度；不把墙面条带、桌面或黑色地垫的缺失点当成地面。
- 这是固定机位的倾斜/高度估计，不是移动相机 SLAM。水平位置和绕竖直轴的朝向不可由重力与地面平面确定，沿用初始标定。运动或异常 IMU 样本不更新外参；日志用 `gravity=held` 表示。移动机位后需重新标定。
- `vision.log` 每约 5 秒记录更新状态和高度来源；`vision_metrics.json` 的 `camera_pose_samples` 保存最近 4096 个已处理图像的帧号、设备时间和实际外参。`initial_calibration` 明确表示高度仍由初始标定提供。

## 在线时序与加速

- ViMo 每次处理最近 16 个已处理的真实裁剪帧，读取当前帧的末行结果。首条 z 要等 16 帧历史，随后每个有效输入帧都可生成 z，使用零帧前视。
- 保留原模型、根坐标、两级权重和 UFO B 输入格式。在线足底校正、足锁及 IK 用当前和历史样本。B 的速度用后向差分和单侧高斯，直接发送当前 z。原包的中心滤波和未来 z 平均已替换，因此运动序列的在线输出会与原包的固定延迟模式有差异。
- 默认加速路径缓存 GPU 上的裁剪和 ViT 特征，窗口每滑动一次只执行一个新裁剪的 ViT。CUDA 上将 ViT 的线性层和卷积权重预置 FP16，Ampere 及之后的 GPU 在 ViMo 时序和解码矩阵乘法使用 TF32。检测器权重与现有 YOLOv8x 缓存一致时，复用通过校验的 TensorRT 引擎，继续跟踪单人 ID。`--detector-backend torch` 可改用 Torch。`--vision-profile legacy` 用于对照整窗 ViMo 的计算成本，仍只输出当前帧。
- 输入队列仅保留最新帧。处理速度低于相机采集率时会跳过尚未开始处理的帧，输出使用真实采集时间。视觉端仍丢弃处理完成时超过 200 ms 的参考；M0 接收端的总年龄上限为 300 ms，包含等待下一次视觉更新的时间，V8 配置继续限制为 200 ms。M0 + TRAM 参考过期后停止使用旧 z，按现有 5 秒流程回默认站姿，恢复后需重新按 B，不再因一次参考过期锁死进程。R2、机器人反馈异常和关节保护仍保留。人物丢失、身份改变或长间隔会结束本段，清空历史，以新轨迹建立参考；V8 回到 AMO 后需重新按 B。

ViMo 使用 `--hmr-backend auto` 或 `torch`。TensorRT 选择应用于 YOLOv8x 检测器。旧 HMR2 引擎的输入输出与 ViMo 不同。


## TCN 视觉加速

CUDA 相机 `--vision-profile auto` 使用已验证的低延迟路径；`legacy` 为对照，文件回放/CPU 保留原路径。头部和 TCAM 的数学及上下文更新频率不因本次重构变化。TRAM 的 ViMo 与旧 HMR2 TensorRT 引擎不同，不可混用。

```bash
bash scripts/setup_ufo_vision_accel.sh
PYTHONPATH=. .venv-video/bin/python scripts/prepare_ufo_vision_accel.py --device cuda:0
PYTHONPATH=. .venv-video/bin/python scripts/validate_ufo_vision_accel.py --device cuda:0
```

缓存为 `.local/vision_accel`，由 manifest 校验；`--hmr-backend`、`--detector-backend`、`--vision-profile` 在各入口统一传递。指标须区分真实视觉更新率、窗口内部逻辑输出和控制读取率。原始包、SDK、安装环境留在项目内，基础 Conda 环境不改动。
