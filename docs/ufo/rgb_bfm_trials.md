# RGB-BFM · Teacher 位置、速度和 C_full4 实验

在原来的启动命令末尾追加参数。省略下面六项即为原部署默认行为，旧实验环境变量不再生效。沿用现有模型、缓存、时钟、动作保护和真机授权流程。每次改动后重启该次实验。当前只完成服务器 CPU 验证。

## 相机仿真

在 RoboJuDo 仓库根目录运行。以下示例同时开启三项速度修正和 XY 读出，航向保留完整 C，并记录计时。只测第一阶段速度时，保留 `--teacher-angular --teacher-joint`，去掉另四项即可。只有 XY 需要下文的系数和标定文件。

~~~bash
.venv/bin/python scripts/run_ufo_camera_demo.py \
  --policy-version c-full4 --variant teacher --with-amo \
  --camera-backend k4a --camera 0 --vision-profile low-latency \
  --display_ref --record \
  --teacher-angular --teacher-joint --teacher-valid-dt \
  --xy-config .local/xy/camera.json --yaw-blend full \
  --trace-dir .local/traces/run01
~~~

| 启动参数 | 省略时 | 作用 |
|---|---|---|
| `--teacher-angular` | 关闭 | 用最新有效区间填充末行 31 个刚体的角速度，再按原高斯核平滑 |
| `--teacher-joint` | 关闭 | 用最新区间计算末行 29 个关节速度 |
| `--teacher-valid-dt` | 关闭 | 以实际采集时刻或视频 PTS 计算有效区间的线速度、角速度和关节速度，跳过保持帧 |
| `--xy-config JSON` | 原始参考 | 固定机位的 Teacher 水平位置读出 |
| `--yaw-blend {full,mid,adaptive}` | `full` | 完整 C、方向中点或自适应混合，仅限 C_full4 |
| `--trace-dir DIR` | 关闭 | 记录计时事件。自动创建目录，每次实验请换新目录 |

三个布尔开关出现即启用，不接受 0 或 1。路径可用绝对路径或相对启动目录的路径，含空格时加引号。配置内的系数文件相对 JSON 所在目录解析。

- `scripts/run_ufo_camera_demo.py` 与 `scripts/run_ufo_workstation_real.py` 共享以上接口。沿用原有相机和网络参数。前三项和 XY 仅用于 `--variant teacher`。航向仅用于 `--policy-version c-full4`。计时目录同时传给视觉和控制进程。
- 单独启动 `scripts/run_ufo_video_source.py` 或 `scripts/benchmark_ufo_vision.py` 时可用视觉参数和计时。单独启动 `scripts/run_pipeline.py` 时可用航向参数和计时。
- 批量视频脚本 `scripts/run_ufo_video_experiments.py` 使用原有 `--variants` 列表。视觉选项只传给列表中的 teacher，计时结果按变体分目录。该脚本沿用 M0 控制，不能设置航向混合。`--mode transport` 只回放已有 z，此时不接受视觉选项，计时只覆盖控制端。
- XY 视频采用实时流时序，不做离线补帧，也不额外发送离线结束包。批量脚本会在视觉进程正常退出后通知本次启动的 M0 仿真进程收尾并写报告。若单独启动视频源，外部控制进程仍按实时流处理，需单独结束。

## HMR2 水平位置参考

仅显式指定 `--variant teacher` 时可用。模型复用当前图像的 HMR2 特征和人体框，在 FK/B 编码完成后修正根参考的水平位置。相同帧、相同速度开关下，开关 XY 不改变 z、根高度、四元数或关节角。C_full4 沿用原控制输入，比较结果时要分开看参考与机器人轨迹。本分支不包含将新 XY 写回 FK/B 的仿真干预。

### 准备实际机位

在仓库根目录使用已有视觉环境。把另行取得的 `token.npz` 放在 `.local/xy/`，模型与相机标定均不提交 Git。Azure Kinect 请按[实验速查](../experiment.md)自动生成 `.local/xy/camera.json`。其他相机可按以下模板手工填写，使用前须将所有 null 替换为标定数值。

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

- image_size 按宽、高填写，intrinsic 的四个空位依次为 fx、cx、fy、cy，单位为像素。标定须匹配进入检测器的实际画面，包括旋转、去畸变和裁剪。Kinect 自动标定会记录 `camera_rotate` 和 OpenCV 顺序的八个 `distortion` 系数，仅校正位置读出所用的三条射线。已经去畸变的画面请省略 `distortion`，避免重复校正。首帧会校验尺寸。
- up 是世界竖直向上方向在相机系中的单位向量，相机正轴依次指向画面右方、下方和镜头前方。height_m 为光心到水平地面的垂直距离，单位米。固定单机位、单人全身、画面不镜像。改变机位或视角后需复核标定。
- 首帧锚定原始解码位置。按人体位移的 0.8 倍估计相机水平面上向右、远离镜头的位移。不能作为机器人自身里程计。靠近起点的小幅前后运动受滤波抑制。长时间遮挡后重新锚定会丢失期间的位移。

### 开关对照与录制

先检查选中模型和配置。此命令不会打开相机或控制连接，实际画面尺寸仍需在首帧验证。

~~~bash
.venv-video/bin/python scripts/run_ufo_video_source.py \
  --variant teacher --camera 0 --camera-backend k4a --vision-profile low-latency \
  --xy-config .local/xy/camera.json --check-runtime
~~~

在相同相机、模型、动作和时钟下，用上面的相机仿真命令做配对比较。A 省略六项参数，B 只开 XY，C 只开角速度和关节速度，D 在 C 上再开 XY。比较 A/B 和 C/D。再单独切换有效采样间隔和航向参数。记录计时时给各组分配不同的目录。

- 查看参考窗的 `XY hmr2` 和 `vision_metrics.json` 的 `teacher_postprocess`，启用时为 `fixed_camera_xy_readout_only`。同时打开参考显示与录制，可在 `decoder_reference.jsonl` 查看 xy_readout、xy_disabled、xy_bad_frames，在 `frames.jsonl` 对照参考与仿真位置。外层漏检先保持整包或触发流重置，内部坏观测计数不等于漏检总数。
- 视频对照应使用与该相机标定匹配的原始画面和全新输出目录。以下入口以实时方式回放并记录根参考与 z，无需启动机器人进程。视频源指定 XY 后自动使用实时回放时序，避免用未来帧回填检测框。

~~~bash
.venv-video/bin/python scripts/benchmark_ufo_vision.py \
  --video .local/xy/input.mp4 --variant teacher --vision-profile low-latency --emit-root \
  --xy-config .local/xy/camera.json --output-dir .local/xy/replay01
~~~

将 `.local/xy/input.mp4` 换成实际视频路径。查看 `packets.json`、`metrics.json` 和 `z.npy`，按 source_frame_id 匹配有效帧。实时时钟下可能跳帧，两次运行的数组不一定等长。

## 速度与航向配对实验

从同一基线依次单开 `--teacher-angular`、单开 `--teacher-joint`、两者同时开启。保持两者开启再单独切换 `--teacher-valid-dt`。比较 C 强度时保持输入路径相同。所有实验复用相同视频、采样时刻、起始姿态和扰动，记录每次开关组合。保留原始误差、跌倒、漏帧和重复帧。

启用 `--teacher-valid-dt` 时，历史只在接收新姿态后更新。首次姿态左填充，跳过的格子复用上一次真实姿态的采集时间。真实时钟重复、回退或无效时拒绝该输入，需要重置会话。间隔下限为 1/60 秒，避免相机缓冲突发读取时产生异常速度。直接调用解码器且未给采集时间时退回逻辑时钟。无未来帧等待，无法重建缺失期间的加速度。

adaptive 以 50 Hz 控制为准。重置与重新校准后首步用完整 C。角误差减去原有手动修正后环绕，1° 至 5° 之间平滑过渡。参考每次转动量在 0.25° 到 1° 之间平滑过渡，并按每周期 0.85 衰减。两者取较大的需求量，强度范围 0.5–1，单周期最多增加 0.125 或减少 0.04。混合后恢复原编码范数。两方向几乎抵消时回退到完整 C。此处数值是实验参数。策略指标中保存 yaw_blend_mode、yaw_blend_strength、yaw_blend_fallbacks。

## 计时

两个进程共享同一目录。只在正常退出时写入各自的 JSONL。每进程最多保留最近 65536 个事件。独立运行的每份报告只合并一次会话的匹配文件。命令在 RoboJuDo 根目录执行。

~~~bash
.venv/bin/python scripts/ufo_trace_report.py .local/traces/run01/*.jsonl
~~~

- 报告含 P50、P95、P99、周期耗时超过 20 ms 的比例、重复消费、跳帧、未配对、视觉保持和反馈失效计数。采集时间为相机读出时刻或视频预定 PTS，不包含相机曝光延迟。
- feature_host 包含检测及特征提取的主机调用，tcam_host 和 decode_host 分别覆盖 TCAM 提交、解码与回拷。异步 GPU 工作可能在后续阶段完成。state_b 为状态处理和 B 的主机耗时。各段分位数不能直接累加。
- 以进程单调时钟标记原始输出、保护后命令与下一次反馈。仿真用轮询时刻。DDS 要求反馈的 tick 向前且实际收到的时间晚于该次命令，过期样本单列。反馈朝目标移动至少 0.01 rad 只代表下一周期观察到运动，无法归因到单条指令。
- C_full4 的同帧根参考使用本地 RZ03 数据包。TCP 的 RZ02 路径只统计已校时的保守上界，不承载此处的 C_full4 根参考。发送返回时间可能晚于接收端读取，出现负区间时单列无效，不参与分位数。
- 覆盖计数 overwritten 非零、强制退出、会话缺边或时钟异常都会影响计数。不得将未配对数量直接解释成网络丢包率。本地分析输出只留在实验服务器。

第二阶段的轨迹替换、足部支撑和编码外推归入 RGB-BFM 评估代码。此候选的部署路径不会读取人体真值、TRAM 数据或外部估计器。
