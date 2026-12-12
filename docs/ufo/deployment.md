# UFO 测试命令

C_full 对应命令参数 `c-full4`。以下统一使用 k4a 0；真机网卡为 `enp8s0`。

真机命令保持不变，仍需 `UFO_REAL_ROBOT_OK=1`。启动不再运行独立只读预检、P99 准入或重复视觉运行检查，也不读取/生成 `real_readiness.json`；模型正常加载、A→Y→B 标定、运行时反馈与回退检查保留。

以下所有**仿真命令**均可追加 `--record`，保存上半部 RGB、下半部机器人执行画面的 MP4（960×1080，25 FPS）。窗口仍正常显示；正常退出后完成视频封装。

录像位于仓库根目录 `output/record/<控制模型>_<视觉模型>/<时间戳>/record.mp4`，例如 `output/record/c_full_tcn_gru/2026_1124_1222/record.mp4`。同一分钟重复运行自动添加 `_01` 等序号；每次目录还保存 `recording.json` 和逐帧时间戳。上下画面按实际时间录制，保留跟随延迟。此参数不用于真机命令。

实时 TCN/TCN-GRU 默认容忍连续 9 帧人物漏检，期间复用最后有效 z（TCN-GRU 同时复用根姿态）；第 10 帧才报告人物丢失并触发原有回退/停止。检测恢复立即清零计数。计数按实际执行检测的帧计算，不按 50 Hz 控制循环计数。无需新增参数；可加 `--show-detection-box` 观察检测框。

## 公共环境

```bash
cd /home/kz/my_code/util/deploy/RoboJuDo
export PYTHONPATH=.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

## 1. C_full + TCN-GRU

### 仿真

```bash
.venv/bin/python scripts/run_ufo_camera_demo.py \
  --policy-version c-full4 --variant tcn-gru --with-amo \
  --camera-backend k4a --camera 0 \
  --vision-profile low-latency
```

### 真机

```bash
UFO_REAL_ROBOT_OK=1 .venv/bin/python scripts/run_ufo_workstation_real.py \
  --net-if enp8s0 --policy-version c-full4 --sensor-clock dds-source \
  --variant tcn-gru --with-amo \
  --camera-backend k4a --camera 0 \
  --vision-profile low-latency \
  --show-detection-box
```

## 2. m0 + TCN-GRU

### 仿真

```bash
.venv/bin/python scripts/run_ufo_camera_demo.py \
  --policy-version m0 --variant tcn-gru --with-amo \
  --camera-backend k4a --camera 0 \
  --vision-profile low-latency
```

### 真机

```bash
UFO_REAL_ROBOT_OK=1 .venv/bin/python scripts/run_ufo_workstation_real.py \
  --net-if enp8s0 --policy-version m0 --variant tcn-gru --with-amo \
  --camera-backend k4a --camera 0 \
  --vision-profile low-latency
```

## 3. m0 + TCN

### 仿真

```bash
.venv/bin/python scripts/run_ufo_camera_demo.py \
  --policy-version m0 --variant tcn --with-amo \
  --camera-backend k4a --camera 0 \
  --vision-profile low-latency
```

### 真机

```bash
UFO_REAL_ROBOT_OK=1 .venv/bin/python scripts/run_ufo_workstation_real.py \
  --net-if enp8s0 --policy-version m0 --variant tcn --with-amo \
  --camera-backend k4a --camera 0 \
  --vision-profile low-latency
```
