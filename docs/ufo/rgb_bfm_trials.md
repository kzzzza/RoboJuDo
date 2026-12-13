# RGB-BFM 仿真对照 · Teacher 位置、速度和 C_full4

供服务器仿真及版本审查使用。部署参考是 `feature/ufo-video-workstation-dds` 的 `3761e091ff154dc89b1f8e9017b61e0b0815b225`。目标是给实时 Teacher 和 C_full4 selected16000 提供可独立比较的输入处理和时序诊断。无需替换模型或重做 TensorRT 缓存。未完成硬件验证，不自动启用。

## 参数与回退

在启动父进程前配置环境变量。现有 camera 和 workstation 父进程向视觉、控制进程继承环境。每次切换需重启整套仿真。其他启动参数、频率、动作保护和模型保持不变。默认配置也用于回退。

| 环境变量 | 默认值 | 选项与作用 |
|---|---|---|
| `RGB_BFM_TEACHER_ANGULAR` | `0` | `1` 用最新有效区间填充末行 31 个刚体的角速度，再按原高斯核平滑，更新对应的 state 和 privileged |
| `RGB_BFM_TEACHER_JOINT` | `0` | `1` 将末行的 29 个关节速度从倒数第二个区间移至最新区间 |
| `RGB_BFM_TEACHER_VALID_DT` | `0` | `1` 在 30 Hz 窗口中识别跨帧保持，用真实采集时刻或视频 PTS 算有效区间斜率，覆盖线速度、角速度与关节速度。与前两项分别控制 |
| `RGB_BFM_YAW` | `full` | `full` 沿用完整 C，`mid` 用方向中点，`adaptive` 按当前航向误差和参考转动量调节 |
| `RGB_BFM_XY_CONFIG` | 未设置 | Teacher 固定机位 XY 读出，指定机位 JSON 的绝对路径。只影响位置参考 |
| `UFO_TRACE_DIR` | 未设置 | 预建的绝对路径，每次只记录一组视觉进程和控制进程，使用新目录 |

~~~bash
# 返回原始模型和输入路径，关闭诊断
unset RGB_BFM_TEACHER_ANGULAR RGB_BFM_TEACHER_JOINT RGB_BFM_TEACHER_VALID_DT RGB_BFM_YAW UFO_TRACE_DIR RGB_BFM_XY_CONFIG
~~~

## HMR2 水平位置参考

仅显式指定 `--variant teacher` 时可用。模型复用当前图像的 HMR2 特征和人体框，在 FK/B 编码完成后修正根参考的水平位置。相同帧、相同速度开关下，开关 XY 不改变 z、根高度、四元数或关节角。C_full4 沿用原控制输入，比较结果时要分开看参考与机器人轨迹。本分支不包含将新 XY 写回 FK/B 的仿真干预。

### 准备实际机位

在仓库根目录使用已有视觉环境。把另行取得的 `token.npz` 放在 `.local/xy/`，模型与相机标定均不提交 Git。按实际相机修改 `.local/xy/camera.json`，以下是字段模板，使用前须将所有 null 替换为标定数值。

~~~json
{
  "schema": "rgb-bfm-hmr2-xy-v1",
  "coefficients": "token.npz",
  "sha256": "8debf00c2e6250b0fc98f9b6a593f341c4b722ec6878b8d69f2ab720a31f4451",
  "image_size": [null, null],
  "intrinsic": [[null, 0, null], [0, null, null], [0, 0, 1]],
  "up": [null, null, null],
  "height_m": null
}
~~~

- image_size 按宽、高填写，intrinsic 的四个空位依次为 fx、cx、fy、cy，单位为像素。标定须匹配进入检测器的实际画面，包括旋转、去畸变和裁剪。读出模块不会自行校正镜头畸变。首帧会校验尺寸。
- up 是世界竖直向上方向在相机系中的单位向量，相机正轴依次指向画面右方、下方和镜头前方。height_m 为光心到水平地面的垂直距离，单位米。固定单机位、单人全身、画面不镜像。改变机位或视角后需复核标定。
- 首帧锚定原始解码位置。按人体位移的 0.8 倍估计相机水平面上向右、远离镜头的位移。不能作为机器人自身里程计。靠近起点的小幅前后运动受滤波抑制。长时间遮挡后重新锚定会丢失期间的位移。

### 开关对照与录制

先运行上面的回退命令，保留相同的摄像头、模型包、动作和时钟。以下 Bash 示例用 k4a 0，其他设备请沿用原有相机参数。每行启动命令独立运行，结束一次再启动下一次。

~~~bash
export PYTHONPATH=.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
xy="$PWD/.local/xy/camera.json"
# 只检查视觉运行环境、权重与配置，不打开相机和控制连接
RGB_BFM_XY_CONFIG="$xy" .venv-video/bin/python scripts/run_ufo_video_source.py \
  --variant teacher --camera 0 --camera-backend k4a --vision-profile low-latency --check-runtime

demo=(.venv/bin/python scripts/run_ufo_camera_demo.py --policy-version c-full4 \
  --variant teacher --with-amo --camera-backend k4a --camera 0 \
  --vision-profile low-latency --display-ref --record)
# A 原始参考
"${demo[@]}"
# B 仅改变水平参考
RGB_BFM_XY_CONFIG="$xy" "${demo[@]}"
# C 仅开启第一阶段速度修正
RGB_BFM_TEACHER_ANGULAR=1 RGB_BFM_TEACHER_JOINT=1 "${demo[@]}"
# D 保持 C 的速度修正并开启水平参考
RGB_BFM_TEACHER_ANGULAR=1 RGB_BFM_TEACHER_JOINT=1 RGB_BFM_XY_CONFIG="$xy" "${demo[@]}"
~~~

对比 A/B 和 C/D。另测 VALID_DT 或 YAW 时每次只改变一个选项。保留默认完整 C 作为对照。环境变量写在命令前，只作用于该次启动。

- 查看参考窗的 `XY hmr2` 和 `vision_metrics.json` 的 `teacher_postprocess`，启用时为 `fixed_camera_xy_readout_only`。同时打开参考显示与录制，可在 `decoder_reference.jsonl` 查看 xy_readout、xy_disabled、xy_bad_frames，在 `frames.jsonl` 对照参考与仿真位置。外层漏检先保持整包或触发流重置，内部坏观测计数不等于漏检总数。
- 视频对照应使用与该相机标定匹配的原始画面和全新输出目录。以下入口以实时方式回放并记录根参考与 z，无需启动机器人进程。常规离线文件模式会向前回填检测框，开启 XY 时会被拒绝。

~~~bash
RGB_BFM_XY_CONFIG="$xy" .venv-video/bin/python scripts/benchmark_ufo_vision.py \
  --video "$video" --variant teacher --vision-profile low-latency --emit-root \
  --output-dir ".local/xy/replay-$(date +%s)"
~~~

先将 `video` 设为视频路径。查看 `packets.json`、`metrics.json` 和 `z.npy`，按 source_frame_id 匹配有效帧。实时时钟下可能跳帧，两次运行的数组不一定等长。

## 速度与航向配对实验

从同一基线依次单开 ANGULAR、单开 JOINT、两者同时开启。保持两者开启再单独切换 VALID_DT。比较 C 强度时保持输入路径相同。所有实验复用相同视频、采样时刻、起始姿态和扰动，记录每次开关组合。保留原始误差、跌倒、漏帧和重复帧。

启用 VALID_DT 时，历史只在接收新姿态后更新。首次姿态左填充，跳过的格子复用上一次真实姿态的采集时间。真实时钟重复、回退或无效时拒绝该输入，需要重置会话。间隔下限为 1/60 秒，避免相机缓冲突发读取时产生异常速度。直接调用解码器且未给采集时间时退回逻辑时钟。无未来帧等待，无法重建缺失期间的加速度。

adaptive 以 50 Hz 控制为准。重置与重新校准后首步用完整 C。角误差减去原有手动修正后环绕，1° 至 5° 之间平滑过渡。参考每次转动量在 0.25° 到 1° 之间平滑过渡，并按每周期 0.85 衰减。两者取较大的需求量，强度范围 0.5–1，单周期最多增加 0.125 或减少 0.04。混合后恢复原编码范数。两方向几乎抵消时回退到完整 C。此处数值是实验参数。策略指标中保存 yaw_blend_mode、yaw_blend_strength、yaw_blend_fallbacks。

## 计时

两个进程共享同一目录。只在正常退出时写入各自的 JSONL。每进程最多保留最近 65536 个事件。独立运行的每份报告只合并一次会话的匹配文件。命令在 RoboJuDo 根目录执行。

~~~bash
python scripts/ufo_trace_report.py "$UFO_TRACE_DIR"/*.jsonl
~~~

- 报告含 P50、P95、P99、周期耗时超过 20 ms 的比例、重复消费、跳帧、未配对、视觉保持和反馈失效计数。采集时间为相机读出时刻或视频预定 PTS，不包含相机曝光延迟。
- feature_host 包含检测及特征提取的主机调用，tcam_host 和 decode_host 分别覆盖 TCAM 提交、解码与回拷。异步 GPU 工作可能在后续阶段完成。state_b 为状态处理和 B 的主机耗时。各段分位数不能直接累加。
- 以进程单调时钟标记原始输出、保护后命令与下一次反馈。仿真用轮询时刻。DDS 要求反馈的 tick 向前且实际收到的时间晚于该次命令，过期样本单列。反馈朝目标移动至少 0.01 rad 只代表下一周期观察到运动，无法归因到单条指令。
- C_full4 的同帧根参考使用本地 RZ03 数据包。TCP 的 RZ02 路径只统计已校时的保守上界，不承载此处的 C_full4 根参考。发送返回时间可能晚于接收端读取，出现负区间时单列无效，不参与分位数。
- 覆盖计数 overwritten 非零、强制退出、会话缺边或时钟异常都会影响计数。不得将未配对数量直接解释成网络丢包率。本地分析输出只留在实验服务器。

第二阶段的轨迹替换、足部支撑和编码外推归入 RGB-BFM 评估代码。此候选的部署路径不会读取人体真值、TRAM 数据或外部估计器。
