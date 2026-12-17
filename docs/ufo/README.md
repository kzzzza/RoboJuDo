# UFO

[模型下载（南京大学网盘）](https://box.nju.edu.cn/d/3bae802d127f4b18adeb/) · 解压位置见[环境准备](environment.md#3-下载并放置模型)。

| 文档 | 内容 |
| --- | --- |
| [环境准备](environment.md) | 安装环境、下载模型、解压位置、相机与 DDS |
| [运行命令](deployment.md) | 五种组合的 sim / real 命令及可替换参数 |
| [单 UFO 行走与视频联合控制](unified.md) | 同一 Actor 下的 G1 手柄、键鼠、USB、双掌和可选 H 反馈 |
| [P0 仿真控制台](p0.md) | 行走、调姿、掌心位姿、补步、任务接口和双模型对照 |
| [开发说明（Agent）](architecture.md) | 实现、数据契约、状态机、扩展与验证 |

| 运控 | TCN | TCN-GRU | teacher |
| --- | --- | --- | --- |
| M0 | 支持 | 支持 | 支持 |
| C_full4 selected16000 | — | 支持 | 支持 |

加 `--ufo-only` 后，行走、跟踪和回退都使用同一个 UFO。旧版双策略命令保留 AMO。V8、V7、TRAM、MLP 的部署接口已移除。
