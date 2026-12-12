# 环境准备

以下命令用于 Ubuntu 24.04 x86_64、Python 3.11、NVIDIA GPU 和桌面显示环境。
当前机器为 RTX 4060 Laptop 8 GB，驱动 580.76.05；PyTorch 2.9.1 / CUDA 12.8。

## 1. 取得代码

克隆部署分支并进入仓库：

```bash
git clone --branch feature/ufo-video-workstation-dds https://github.com/kzzzza/RoboJuDo.git
cd RoboJuDo
```

```bash
cd /path/to/RoboJuDo
sudo apt update
sudo apt install -y build-essential cmake git curl pkg-config ffmpeg \
  libgl1 libegl1 libglfw3 libglib2.0-0 libusb-1.0-0 libxcb-xinerama0
```

已有 Python 3.11 可跳过下面两条；否则使用已安装的 Conda：

```bash
conda create -n robojudo-ufo python=3.11.14 pip -y
conda activate robojudo-ufo
```

## 2. 安装 Python 环境

```bash
python -m venv .venv
python -m venv .venv-video
.venv/bin/python -m pip install --upgrade pip setuptools wheel
.venv-video/bin/python -m pip install --upgrade pip setuptools wheel

.venv/bin/python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
.venv-video/bin/python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install -r docs/ufo/requirements-control.txt
.venv-video/bin/python -m pip install -r docs/ufo/requirements-vision.txt
.venv/bin/python -m pip install --no-deps -e .
.venv-video/bin/python -m pip install --no-deps -e .

source .venv/bin/activate
python submodule_install.py mujoco_viewer
deactivate
.venv-video/bin/python -m pip install --no-deps -e third_party/mujoco_viewer
```

`submodule_install.py` 会初始化并修补 viewer；在新检出的仓库运行。

## 3. 下载并放置模型

下载链接：[南京大学网盘 · UFO 模型包](https://box.nju.edu.cn/d/3bae802d127f4b18adeb/)。
同时下载压缩包和同名 `.sha256` 文件。

文件名：`RoboJuDo_UFO_models_20261212.tar.gz`（约 6.36 GB）。

SHA-256：`650fcaffee5929862c1c1ba155c188fc8ad4210dd416168acfec4d4aa3cca66e`。

```bash
cd /path/to/downloads
sha256sum -c RoboJuDo_UFO_models_20261212.tar.gz.sha256
tar -xzf RoboJuDo_UFO_models_20261212.tar.gz -C /path/to/RoboJuDo
cd /path/to/RoboJuDo
sha256sum -c MODEL_BUNDLE/SHA256SUMS
```

直接解压到仓库根目录，勿再套一层 `models/`。解压结果：

| 路径 | 内容 |
| --- | --- |
| `assets/models/g1/ufo_m0/` | M0 Actor；配套元数据由 Git 提供，B 位于共享视觉包 |
| `.local/ufo_c_full4/` | selected16000 修正模型、冻结 Actor、接口契约 |
| `.local/rgb_bfm/original_pipeline/` | 共享检测/HMR2/TCAM、teacher Decoder/B、机器人资源 |
| `.local/rgb_bfm/tcn_pipeline/` | TCN 及其配套资源 |
| `.local/ufo_tcn_gru/` | TCN-GRU 权重与推理代码 |
| `.local/vision_accel/` | 当前机器生成的视觉加速缓存 |
| `MODEL_BUNDLE/` | 文件清单和逐文件 SHA-256 |

AMO 模型已在 Git 的 `assets/models/g1/amo/` 中，不重复打包。
不需要单独运行各模型安装脚本。包内不包含虚拟环境、录像和旧模型。

## 4. 在本机生成加速缓存

不同 GPU、Torch 或 TensorRT 版本必须重建缓存。以下命令用于部署命令中的 `low-latency`：

```bash
bash scripts/setup_ufo_vision_accel.sh
PYTHONPATH=. .venv-video/bin/python scripts/prepare_ufo_vision_accel.py --device cuda:0
PYTHONPATH=. .venv-video/bin/python scripts/validate_ufo_vision_accel.py --device cuda:0
```

暂不使用 TensorRT 时，可先以 Torch 生成缓存：

```bash
PYTHONPATH=. .venv-video/bin/python scripts/prepare_ufo_vision_accel.py \
  --device cuda:0 --hmr-backend torch --detector-backend torch
```

运行时同时添加 `--hmr-backend torch --detector-backend torch`。
若暂时不生成缓存，运行命令改为 `--vision-profile legacy`，帧率可能下降。

## 5. 相机

普通 USB / 笔记本摄像头无需 Kinect SDK，使用 `--camera-backend opencv --camera 0`。

Azure Kinect 使用 USB 3 接口：

```bash
bash scripts/setup_azure_kinect.sh
sudo install -m 0644 .local/k4a/99-k4a.rules /etc/udev/rules.d/99-k4a.rules
sudo udevadm control --reload-rules
```

重新插拔相机后使用 `--camera-backend k4a --camera 0`。三种视觉前端均无需 TRAM 标定文件。

## 6. 真机 DDS（仅 real 需要）

```bash
bash scripts/setup_unitree_workstation.sh .venv/bin/python
ip -br addr
```

将接机器人网卡设为与机器人相同网段的独立 IP；[Unitree 网络设置](../unitree_setup.md)。
将运行命令中的 `enp8s0` 换成实际网卡。DDS 授权由命令前的 `UFO_REAL_ROBOT_OK=1` 提供。

## 7. 开始实验

按 [运行命令](deployment.md) 启动。人物全身入镜，按 **A → 等待 PREPARED → Y → B**；
B 时保持静止，进入 TRACKING 后做动作。teacher 每次 B 都会重新初始化视觉窗口。
Y/X 回 AMO；sim 空格、real R2 停止；Ctrl+C 正常退出并完成录像。
C_full4 在 TRACKING 中可用 `[` / `]` 调整 yaw 补偿，每次 −5° / +5°；
真机使用右摇杆左右拨动并回中。M0 不使用该补偿。
