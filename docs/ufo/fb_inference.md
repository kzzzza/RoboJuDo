# 冻结 UFO 的目标与奖励推理

仅用于 RoboJuDo 的离线 MuJoCo 实验。默认控制不加载命令库。脚本复用 `run_ufo_tasks.py` 的配对资产、H 和保护逻辑，不读取相邻仓库，不连接硬件。

在 RoboJuDo 根目录运行，按需要选择一套。若使用默认的 `.local/` 资产，可省去 `--asset-root /path/to/assets`。每次生成指定未使用的文件名。

```bash
python scripts/build_ufo_fb.py --model stable --asset-root /path/to/assets --out .local/fb/stable.npz
python scripts/build_ufo_fb.py --model 192m --asset-root /path/to/assets --out .local/fb/192m.npz
```

每次用选定的模型分别执行前进、后退、左移、右移 1 米及原地保持，每条 4 秒。命令库旁的 `*.records/` 记录每条仿真的轨迹、H 有效性、模型指纹及建库统计。额外指定 `--clips /path/to/clips02` 可选用带 SHA-256 清单的 A017/A018 训练片段，仅使用有效的 64+463 维观测，始终用当前 B 重新编码。如果某个目标在 0.18 m/s 范围内不足 10 帧，自动用当前模型的模拟轨迹补充该方向，记录在 `bank.json` 的 `simulation_commands`。

```python
from robojudo.tasks.p0_fb import FBCommands, goal_inference, reward_inference

bank = FBCommands.load(path, sim.actor.backward_sha256)
z = bank.command("forward", "reward")
mixed = bank.command("left", "reward", reference=current_z, weight=0.35)
goal = goal_inference(sim.encoder.backward, obs)
task = reward_inference(sim.encoder.backward, obs, rewards)
```

- `obs` 包含 `state[N,64]` 和 `privileged_state[N,463]`。目标推理返回 `[N,256]`。任务奖励 `[N,K]` 与可选权重逐元素相乘，对 B 输出按列加权求和，再投影至范数 16，得到 `[K,256]`。
- 可用名称是 `forward`、`backward`、`left`、`right` 和 `idle`。对应局部目标速度 ±0.5 m/s 和零速。目标方法选最近的单帧，奖励方法对全部有效帧使用标准差 0.18 m/s 的高斯速度奖励。速度来自离线观测中的骨盆速度，控制时没有仿真真值输入。
- `bank.command` 每次返回独立的 256 维向量。混合使用同一模型的参考向量，权重 0 保留原输入。缓存含 B 的 SHA-256 和内容校验，禁止跨模型混用。只使用自己生成或来源可核验的缓存。
- 这是局部状态分布上的离线近似，未使用原始训练 Replay Buffer。静态目标可能锁住单步姿态，任务编码也不保证速度复现或到点。保留原行走闭环作为默认路径。
