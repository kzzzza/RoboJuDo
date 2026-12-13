# 运行命令

在仓库根目录执行。`c-full4` 即 C_full4 selected16000。相机默认使用 k4a 0。

```bash
export PYTHONPATH=.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

## 1. C_full4 + TCN-GRU

sim：

```bash
.venv/bin/python scripts/run_ufo_camera_demo.py \
  --policy-version c-full4 --variant tcn-gru --with-amo \
  --camera-backend k4a --camera 0 \
  --vision-profile low-latency
```

real：

```bash
UFO_REAL_ROBOT_OK=1 .venv/bin/python scripts/run_ufo_workstation_real.py \
  --policy-version c-full4 --variant tcn-gru --with-amo --net-if enp8s0 --sensor-clock dds-source \
  --camera-backend k4a --camera 0 \
  --vision-profile low-latency
```

## 2. M0 + TCN-GRU

sim：

```bash
.venv/bin/python scripts/run_ufo_camera_demo.py \
  --policy-version m0 --variant tcn-gru --with-amo \
  --camera-backend k4a --camera 0 \
  --vision-profile low-latency
```

real：

```bash
UFO_REAL_ROBOT_OK=1 .venv/bin/python scripts/run_ufo_workstation_real.py \
  --policy-version m0 --variant tcn-gru --with-amo --net-if enp8s0 \
  --camera-backend k4a --camera 0 \
  --vision-profile low-latency
```

## 3. M0 + TCN

sim：

```bash
.venv/bin/python scripts/run_ufo_camera_demo.py \
  --policy-version m0 --variant tcn --with-amo \
  --camera-backend k4a --camera 0 \
  --vision-profile low-latency
```

real：

```bash
UFO_REAL_ROBOT_OK=1 .venv/bin/python scripts/run_ufo_workstation_real.py \
  --policy-version m0 --variant tcn --with-amo --net-if enp8s0 \
  --camera-backend k4a --camera 0 \
  --vision-profile low-latency
```

## 4. C_full4 + teacher

仿真和工作站共用[实验参数与机位标定说明](rgb_bfm_trials.md)。可在原命令末尾追加 `--teacher-angular`、`--teacher-joint`、`--teacher-valid-dt`、`--xy-config .local/xy/camera.json`、`--yaw-blend full` 或 `--trace-dir .local/traces/run01`。省略这些参数保留原行为。

sim：

```bash
.venv/bin/python scripts/run_ufo_camera_demo.py \
  --policy-version c-full4 --variant teacher --with-amo \
  --camera-backend k4a --camera 0 \
  --vision-profile low-latency --display_ref
```

real：

```bash
UFO_REAL_ROBOT_OK=1 .venv/bin/python scripts/run_ufo_workstation_real.py \
  --policy-version c-full4 --variant teacher --with-amo --net-if enp8s0 --sensor-clock dds-source \
  --camera-backend k4a --camera 0 \
  --vision-profile low-latency
```

## 5. M0 + teacher

sim：

```bash
.venv/bin/python scripts/run_ufo_camera_demo.py \
  --policy-version m0 --variant teacher --with-amo \
  --camera-backend k4a --camera 0 \
  --vision-profile low-latency --display_ref
```

real：

```bash
UFO_REAL_ROBOT_OK=1 .venv/bin/python scripts/run_ufo_workstation_real.py \
  --policy-version m0 --variant teacher --with-amo --net-if enp8s0 \
  --camera-backend k4a --camera 0 \
  --vision-profile low-latency
```

## 每条命令可替换或追加的参数

| 参数 | 用法 / 可选值 | 适用命令 |
| --- | --- | --- |
| `--camera-backend opencv --camera 0` | 换普通 USB / 笔记本摄像头；索引按设备修改 | 全部 |
| `--camera-backend k4a --camera 0` | Azure Kinect；多相机时修改索引 | 全部 |
| `--camera-rotate 90` | 顺时针旋转；可选 `0 / 90 / 180 / 270` | 全部 |
| `--show-detection-box` | 在 RGB 预览上显示人物检测框 | 全部 |
| `--no-preview` | 关闭单独的 RGB 预览；不能与人物框同时使用 | 全部 |
| `--vision-profile auto` | CUDA 实时流选择低延迟路径 | 全部 |
| `--vision-profile low-latency` | 单帧实时推理，使用加速路径 | 全部 |
| `--vision-profile legacy` | 普通 Torch 特征路径，无需加速缓存 | 全部 |
| `--hmr-backend torch --detector-backend torch` | 后端各可选 `auto / torch / tensorrt`；用于加速路径 | 全部 |
| `--device cuda:0` | 视觉 GPU；可按实际设备修改 | 全部 |
| `--record` | 保存 RGB + sim 执行视频 | 所有 sim |
| `--display_ref` | sim 显示 RGB + 参考/执行跟随与固定四视图；real 显示独立参考动作 | 仅 teacher |
| `--record --display_ref` | 录制与实时比较窗口相同的四视图 | teacher sim |
| `--net-if enp8s0` | 换成接机器人的网卡 | 所有 real |
| `--sensor-clock dds-source` | 可选 `dds-source / tick` | C_full4 real |
| `--policy-path .local/ufo_c_full4/best.pt` | 同一 selected16000 权重的其他存放路径 | C_full4 |

录像：`output/record/<控制模型>_<视觉模型>/<时间戳>/record.mp4`。
例如 `output/record/c_full_teacher/2026_1212_1530/record.mp4`。
同一分钟重复录制自动加序号；不加 `--record` 不生成录像。
