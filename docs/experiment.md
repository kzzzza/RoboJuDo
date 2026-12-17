# 4060 相机仿真实验

在 RoboJuDo 根目录运行。沿用[现有 Teacher、C_full4 和加速缓存](ufo/environment.md)。

**仅测试 XY 时需要额外模型。** 从[南京大学网盘下载 token.npz](https://box.nju.edu.cn/f/ff85ff3d69ee4bed8885/)，保存到 `.local/xy/token.npz`。不测 XY 可跳过标定。

要边模仿边用摇杆移动、用鼠标调掌位，见[单 UFO 联合控制](ufo/unified.md)。下文保留原 AMO 对照组。

## 1. Azure Kinect DK 标定

关闭占用相机的程序，固定相机，让下方露出大片无遮挡地面。标定生成 `.local/xy/camera.json`。

```bash
.venv-video/bin/python scripts/calibrate_ufo_camera.py --camera-backend k4a --camera 0
```

核对打印的高度，避免把桌面当作地面。地面不可见或估高有误时，追加 `--height-m 1.20`，换成 RGB 镜头中心垂直离地的米数。移动相机后需重标。已有 `camera.json` 时重标要再加 `--overwrite`。若需旋转画面，两条命令使用相同的 `--camera-rotate`。

## 2. 分组对照

先跑一次原始基线。之后每组只在以下命令末尾追加表中参数。按 A → Y → B 进入跟踪，每次重复相同动作，在相机窗口按 q 或 Esc 退出。

```bash
.venv/bin/python scripts/run_ufo_camera_demo.py \
  --policy-version c-full4 --variant teacher --with-amo \
  --camera-backend k4a --camera 0 --vision-profile low-latency --display_ref --record
```

| 追加参数 | 看什么 |
|---|---|
| `--xy-config .local/xy/camera.json` | 确认参考窗显示 `XY hmr2`。静站、前后各走 1 米、侧移再回原点。看参考方向、位移和漂移，XY 不改变控制向量 z |
| `--teacher-angular --teacher-joint` | 快速摆臂、抬腿和急停，比较滞后与抖动 |
| `--teacher-angular --teacher-joint --teacher-valid-dt` | 与上一组比较快动作及跳帧后的稳定性 |
| `--yaw-blend adaptive` | 转身急停，与默认 `full` 比较航向超调。再换成 `mid` 复测 |

## 3. 延迟

给要比较的各组追加 `--trace-dir .local/traces/run01`，每组换新目录。正常退出后查看 P95 和超过 20 ms 的周期占比。

```bash
.venv/bin/python scripts/ufo_trace_report.py .local/traces/run01/*.jsonl
```

[参数、录制结果和回退说明](ufo/rgb_bfm_trials.md)
