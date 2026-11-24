# UFO 测试命令

C_full 对应命令参数 `c-full4`。以下统一使用 k4a 0；真机网卡为 `enp8s0`。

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
  --vision-profile low-latency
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

## 4. C_full + TRAM

### 仿真

```bash
.venv/bin/python scripts/run_ufo_camera_demo.py \
  --policy-version c-full4 --variant tram --with-amo \
  --camera-backend k4a --camera 0 \
  --tram-extrinsics auto-fixed --vision-profile auto
```

## 5. m0 + TRAM

### 仿真

```bash
.venv/bin/python scripts/run_ufo_camera_demo.py \
  --policy-version m0 --variant tram --with-amo \
  --camera-backend k4a --camera 0 \
  --tram-extrinsics auto-fixed --vision-profile auto
```

## 6. C_full + TRAM（2s 缓冲）

### 仿真

```bash
.venv/bin/python scripts/run_ufo_tram_buffered_sim.py \
  --model c-full4 --camera 0 --playout-delay 2 \
  --show-camera --wait-for-start \
  --output ".local/tram_buffered_sim/c_full4_$(date +%Y%m%d_%H%M%S)"
```

## 7. m0 + TRAM（2s 缓冲）

### 仿真

```bash
.venv/bin/python scripts/run_ufo_tram_buffered_sim.py \
  --model m0 --camera 0 --playout-delay 2 \
  --show-camera --wait-for-start \
  --output ".local/tram_buffered_sim/m0_$(date +%Y%m%d_%H%M%S)"
```
