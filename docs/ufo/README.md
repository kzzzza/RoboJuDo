# UFO 部署

控制接口为原始 **M0**、**V8 yaw 残差策略**、**C_full4 selected16000 z 修正策略**，AMO 用作可选平衡与回退。视觉接口为 **TCN、TCN-GRU、teacher**。

| 控制接口 | TCN | TCN-GRU | teacher | 辅助 AMO |
| --- | --- | --- | --- | --- |
| M0 | z | z | z | 可选 |
| V8 | 不支持：缺少根姿态 | 同帧 z/root | 同帧 z/root | 必需 |
| C_full4 | 不支持：缺少根姿态 | 同帧 z/root | 同帧 z/root | 必需 |

- [部署与操作](deployment.md)：工作站、MuJoCo、Jetson/SSH、文件回放、启动检查。
- [架构与模型扩展](architecture.md)：原生注册接口、数据契约、扩展示例、命令迁移。
- [模型、相机与加速设置](models-camera.md)：模型安装、TCN-GRU 独立安装、相机与漏检宽限。
- [验证记录](validation.md)：软件与隔离回环结果，以及尚未完成的现场验收。

工作站和 MuJoCo 支持 M0/V8/C_full4，Jetson/SSH 保留原有 M0 链路。支持某个组合不表示其持续真机动作已通过验收。模型、缓存、输出均留在仓库的 `.local/` 或已有 `assets/` 路径；权重不提交 Git。

所有命令在 RoboJuDo 根目录执行，推荐先设置 `export PYTHONPATH="$PWD"`。保留 `.venv` 控制环境与 `.venv-video` 视觉环境。
