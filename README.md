# 四足机器人强化学习控制与运动自适应

[![CI](https://github.com/yeezhouyi/a1-rl-locomotion/actions/workflows/ci.yml/badge.svg)](https://github.com/yeezhouyi/a1-rl-locomotion/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE) [![Release v2.1](https://img.shields.io/github/v/release/yeezhouyi/a1-rl-locomotion)](https://github.com/yeezhouyi/a1-rl-locomotion/releases/tag/v2.1)

基于 Unitree A1 仿真模型，研究 **单阶段非对称 Actor-Critic（DreamWaQ 盲走速度与隐式地形表征）、10 级地形课程 3-Seed 复现、C++17 ONNX 双频 Sim2Sim 复合跑道一镜到底部署**（V2 / V2.1），并完整保留早期 **CPU PPO/RMA 与 GPU Brax 基线**（V1）。所有数据均来自实测记录，保留对照实验、三种子方差与已知失败边界。

**V2 / V2.1 入口：[▶ 在线演示页（含 42s 一镜到底视频）](https://yeezhouyi.github.io/a1-rl-locomotion/) · [v2.1 Release（ONNX + XML 1 分钟体验）](https://github.com/yeezhouyi/a1-rl-locomotion/releases/tag/v2.1) · [V2/V2.1 完整实测报告](docs/v2_results.md) · [V2.1 运行手册](tools/v2/README_V2.md) · [Colab 复现 Notebook](https://colab.research.google.com/github/yeezhouyi/a1-rl-locomotion/blob/main/notebooks/v2_colab_runner.ipynb)**

**V1 入口：[下载90秒视频](https://github.com/yeezhouyi/a1-rl-locomotion/releases/download/v1.0-demo/A1_terrain_demo.mp4) · [v1.0-demo 模型与证据](https://github.com/yeezhouyi/a1-rl-locomotion/releases/tag/v1.0-demo)**

https://github.com/user-attachments/assets/0436f314-6b53-4b60-a4d8-a399daf7f153

## V2.1 升级：统一全地形单模型（自然四足步态 3-Seed 基准 + C++17 42 s 一镜到底）

V2.1（`--v21-unified`，`147e5ac` / `1804fc9`，70M 步从零训练 × 3 独立种子 `SEED=0/1/2`）在不增加任何外部传感器的前提下，通过 **高站姿 `(0, 0.72, -1.44)` + 支撑足相对高度（`base_height=-7.0`）+ 从零分关节缩放 `(0.30, 0.70, 0.75)` + `H=10` 历史窗 + 训练期 DreamWaQ 接触/高程隐式解码头 + 8 路膝/小腿非足部触地与防过度蜷缩约束（`undesired_contact=-2.5`, `calf_fold=-5.0`）+ 四象限力矩-转速包络 + Warp `warn_overflow=0` 零阻塞加速（Colab L4 `65k sps` / RTX 4060 `58k sps`）**，在实现标准四足脚掌对角小跑步态的同时，彻底终结了 V2.0「坡面 vs 台阶」模型割裂与离散凸台欠速问题：

```mermaid
flowchart LR
    subgraph TrainOnly["训练期特权监督（零部署开销）"]
        PC["特权 Critic (108D)"]
        DEC["DreamWaQ 解码头 (4足触地 BCE + 45D高程 MSE)"]
    end

    OBS["本体感知历史 (45D x 10 = 450D)"] --> ENC["DreamWaQ 编码器 (beta-VAE)"]
    ENC -->|"v_hat (3D) + z (16D)"| ACT["Actor MLP (50 Hz ONNX, 839 KB)"]
    OBS -->|"当前帧 o_t (45D)"| ACT
    ENC -.->|"训练期辅助损失"| DEC
    PC -.->|"非对称 PPO/GAE"| ACT

    ACT -->|"q_target (12D)"| DELAY["15 ms 延迟环形队列"]
    DELAY --> PD["500 Hz 显式 PD + 四象限力矩-转速包络"]
    PD -->|"tau (12D)"| SIM["CPU MuJoCo (deploy_cpp, 零堆分配)"]
    SIM -->|"IMU + 关节状态"| OBS
```

| 评测维度 | V2.0 基线边界 | V2.1 统一单模型实测（`147e5ac`，`3 seeds` `mean ± std`） |
|---|---|---|
| **30 赛道盲走：斜坡（5°→20°）** | 强高姿惩罚导致下坡触底（`min_z=0.048 m`） | **L1–L10 全 10 级 `100.0 ± 0.0%`**（3/3 种子全满通） |
| **30 赛道盲走：台阶（3→12 cm）** | 单模型最高 8 cm `28.1%`，9–12 cm `0%` | 3–8 cm `99.0–100%`，**10 cm（L8 门控）`99.0 ± 1.8%`（3/3 全过）**，11 cm `92.7±10.0%`，12 cm `80.2±24.3%` |
| **30 赛道盲走：离散凸台（±2→±6 cm）** | 欠速导致通过率仅 `0–68.8%` | L2–L9 **`100.0 ± 0.0%`**、L10 `99.0±1.8%`；L1 `71.9±48.7%`（`s0/s1=100%`，`s2=15.6%` 异常波动如实保留） |
| **平地 5 场景 OOD（`64 ep/场景`）** | Nominal `0.164±0.008`、Payload `0.158±0.001` | **15/15 全部通过 Gate**：**Nominal `0.1184±0.0066`**（优于 Phase 1 Oracle `0.132`）、**Payload `0.1161±0.0048`**（`CoT=0.832`）、High Fric `0.1230±0.0043`、Slippery `0.1867±0.0171`（`100%` 存活）、Push `0.1782±0.0015`（`98.96%` 存活） |
| **C++17 ONNX 跨引擎 Sim2Sim（`s0`）** | 平地、斜坡、台阶分属不同模型独立短片 | **单一自包含 ONNX 模型**（误差 `2.44e-6`）零跌倒通关 `flat`（`RMSE=0.084`）、`slope:5`（`0.058`）、`stair:5`（`0.096`）、`discrete:5`（`0.062`）及 **42 s `composite_demo` 一镜到底**（平地侧推→15°坡→±5 cm块→8.5 cm阶→原地左转→零速急停），全场景 `min_z = 0.309–0.329 m`，42 s 本地 WSL CPU 推理 **`p50 = 22.9 μs / p99 = 73.4 μs`**、`est_mae = 0.038 m/s`、`69.7 W` |

## V2 架构演进：非对称 AC + 地形课程 + C++17 ONNX Sim2Sim

V2 在不改动 V1 基线（`src/rma_local/`、`tools/gpu_*.py`）的前提下，于 `tools/v2/` 与 `deploy_cpp/` 构建了端到端盲走控制与跨引擎部署链路（`sim_dt = 0.002 s`、500 Hz 显式 PD `Kp=30.0, Kd=0.8`、`solver_iterations = 12`、`ls_iterations = 20`）：

| 阶段 | 核心内容 | 实测结果与边界 |
|---|---|---|
| **Phase 1：算法对照** | 45D 本体感知 × `H=6` 历史（270D Actor）+ 显式速度/隐变量估计器（DreamWaQ-lite）+ 108D 特权 Critic，4 算法 × 3 种子对照 | `12/12` 稳定行走；Nominal RMSE：Oracle `0.132±0.009` < RMA `0.146±0.018` < **Asym+Est `0.164±0.008`** < DR-PPO `0.195±0.034` m/s；Asym+Est 全场景 100% 存活、`vel_est_mae = 0.035–0.054 m/s`、`CoT = 1.10`；`H=10` 消融冷启动从 `0.38 s` 降至 `0.20 s` |
| **Phase 2：10 级地形课程** | 260 个静态 `margin="0"` box 几何体（30 赛道：斜坡 5°–20°、离散凸台 ±2–±6 cm、台阶 3–12 cm）；L4 稳态吞吐 **65k–75k ctrl-steps/s** | V2.0 经历了 100M 低级遗忘与 `Run 2`（过坡卡阶）/`Run 3`（过阶下坡触底）的物理权衡，并验证了 `per-joint-scale` 不可从标量 `0.5` 热启动；**V2.1 从零统一方案（见上表）已在 3 种子上完整攻克**，详见 [docs/v2_results.md](docs/v2_results.md) |
| **Phase 3：ONNX 与 C++17 部署** | Flax `.npz` → PyTorch → 单文件 ONNX (`opset 17`) 三方对拍；零堆分配 C++17（50 Hz ONNX + 500 Hz 显式 PD + 四象限力矩-转速包络 + 15 ms 延迟队列 + `±1.0 m/s` 双向侧推） | 1,000 样本三方最大误差 `2.44e-6`（`< 1e-5` 门禁通过）；V2.1 单模型 `H=10` 在 42 s `composite_demo` 一镜到底中 **`fallen = false`**，`min_z = 0.327 m`，本地 WSL CPU 推理延迟 **`p50 = 22.9 μs / p99 = 73.4 μs`**（`< 500 μs` 门禁 6.8× 余量） |

### V2 / V2.1 实测图表与视频

![Phase 1 算法 OOD 泛化与冷启动对照](docs/media/fig1_algo_ood_coldstart.png)

![Phase 2 30 赛道盲走地形热力图（V2.1 147e5ac 3-Seed）](docs/media/fig2_terrain_curriculum_heatmap.png)

![Phase 3 C++17 ONNX Sim2Sim 速度跟踪、抗推恢复与推理延迟（V2.1 147e5ac）](docs/media/fig3_sim2sim_vel_push_tracking.png)

- **V2.1 单模型 42 秒复合跑道一镜到底（C++17 同源轨迹回放）**：[在线播放](https://yeezhouyi.github.io/a1-rl-locomotion/) · [a1_v21_composite_oneshot.mp4](docs/media/a1_v21_composite_oneshot.mp4)
- V2.0 历史对照录屏与遥测：[平地 15 s 录屏](docs/media/a1_v2_sim2sim_15s.mp4) · [sim2sim_telemetry.csv](docs/media/sim2sim_telemetry.csv) · [平地 15 s 双向侧推回放](docs/media/a1_v2_sim2sim_15s_replay.mp4) · [slope:5 13.3° 上下坡 7.01 m](docs/media/a1_v2_sim2sim_slope_l5.mp4) · [stair:5 8 cm 上下台阶 5.64 m](docs/media/a1_v2_upright_stair_l5.mp4)
- 完整实验设计、3-Seed 统计窗口与失败边界见 [docs/v2_results.md](docs/v2_results.md)，训练/导出/C++ 编译命令见 [tools/v2/README_V2.md](tools/v2/README_V2.md)。

## V1 基线：CPU RMA 与 GPU 课程对照

![A1 完整上下坡演示](docs/media/slope.jpg)

视频包括六级 **3.5cm 台阶**、**6.84° 上下坡**、变速停走与转向。四段任务各保留完整20秒、原速回放，画面显示指令/实际速度。控制方式为 **PPO 速度策略＋高层航向反馈**；这是仿真验证，没有真机部署。

## 项目贡献

| 部分 | 实现与复用边界 |
|---|---|
| V2 / V2.1 非对称 AC 与地形课程 | 独立实现 Flax/JAX 45D×H 盲走策略 + DreamWaQ 速度/接触/局部高程隐式解码器、10 级 box 地形课程、4 算法与 V2.1 统一单模型 3 种子基准及一键 Colab 复现 |
| V2 / V2.1 C++17 ONNX Sim2Sim | 独立实现 Flax→PyTorch→ONNX 三方对拍导出、零堆分配 C++17 双频（50 Hz / 500 Hz）控制环、四象限力矩-转速包络、15 ms 延迟队列、42 s 复合跑道一镜到底与 CPU MuJoCo 遥测/视频管线 |
| CPU PPO / RMA（V1） | 独立实现PPO/GAE、特权教师、历史适应器、域随机化及固定/零隐变量、打乱历史对照 |
| GPU PPO（V1） | 复用Brax PPO和Playground任务，适配A1传感器、PD控制、碰撞、资产与独立评估 |
| 诊断与任务扩展 | 原地站立诊断、奖励配置探索、地形空间覆盖、约束容量及检查点恢复故障修复 |
| 地形与演示 | 本地真实box台阶/坡面；参考legged_gym航向指令反馈；完整穿越验收、逐步轨迹与视频 |

V1 的 GPU actor为48维，含局部线速度；critic为123维特权观测，**没有RMA历史适应器**，与CPU的45维盲行策略不可直接归因比较（V2 / V2.1 已统一为 45 维本体感知历史盲走）。源码归属及许可证见[第三方声明](THIRD_PARTY_NOTICES.md)和[来源说明](docs/gpu_sources.md)。

## V1 实测结果

| 实验 | 结果 | 解释 |
|---|---|---|
| RTX 4060 Laptop同步仿真探针 | 1,024并行，约31,585控制步/秒 | 仅物理rollout吞吐，不是PPO完整训练速度 |
| 平地指令固定保留集 | 8/8达标，0跌倒 | 单训练seed，每类2回合 |
| 新粗糙空间保留集 | 直接迁移1/8 → 追加训练7/8 | 仍1次跌倒；额外预算/分布变化，不是等预算消融 |
| 低台阶/缓坡＋航向反馈保留集 | 旧模型8/8，专门续训8/8 | 不能声称续训提高通过率 |
| 专门地形续训、纯yaw-rate开发集 | 4/8，无跌倒、4次偏离通道 | 高层反馈是完整展示的组成 |
| CPU RMA多种子确认 | 3种子×7方法×11场景，共1,155回合 | 种子差异大，未证明适应器稳定优于基线 |
| 传感器/优化压力测试 | 432回合 | 保留无收益与40ms观测延迟失败边界 |

地形任务达标要求完整20秒、无跌倒/越界、最终x≥6m、平面速度向量RMSE<0.2m/s、yawRMSE<0.3rad/s。视频按每场景首个达标回合选取，不代表公开了所有评估视频；全部8回合指标在[evidence](evidence/README.md)，两组轨迹在Release。

[V2/V2.1 基准报告](docs/v2_results.md) · [坡地台阶结果](docs/gpu_course_results.md) · [GPU结果与故障分析](docs/gpu_results.md) · [CPU多种子结果](docs/third_results.md) · [传感器压力测试](docs/fourth_results.md)

## 快速开始：CPU核心实现

Python 3.12，建议独立虚拟环境。GPU不是运行CPU链路的前提。

```bash
git clone https://github.com/yeezhouyi/a1-rl-locomotion.git
cd a1-rl-locomotion
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv/Scripts/Activate.ps1
python -m pip install -e '.[test]'
python tools/fetch_assets.py
python -m pytest -q
python tools/run_experiment.py --out outputs/smoke_demo --ppo-iterations 2 --adapt-iterations 2 --episodes 1
```

最后一条是链路试跑，不保证学会行走。`fetch_assets.py`按`assets-lock.json`核验A1资产、保留其BSD许可证。需要CPU版Torch时可先从PyTorch CPU索引安装；本仓库不附CUDA依赖缓存。

## GPU复跑：已有检查点

实测环境为Linux / WSL Ubuntu24.04、RTX4060 Laptop 8GiB、Python3.12，JAX0.8.2、MuJoCo/MJX/mujoco-warp3.15.0、Brax0.14.2、Warp1.18.0。Windows CPU与Linux GPU使用**不同虚拟环境**。驱动和CUDA能力必须匹配，初次依赖下载与编译不包含在训练内部计时中。

1. 在Linux或WSL中，把整个项目放在有足够空间的磁盘；脚本不修改已有WSL环境、不创建磁盘镜像。
2. 准备单独GPU环境和固定上游快照：

```bash
bash tools/setup_gpu_public.sh
source .venv-gpu/bin/activate
python -c "import jax; print(jax.default_backend(), jax.devices()); assert jax.default_backend() == 'gpu'"
```

3. 使用CPU虚拟环境执行资产获取/生成（此前已安装MuJoCo3.3.5）：

```bash
.venv/bin/python tools/fetch_assets.py
.venv/bin/python tools/build_gpu_a1_assets.py --out outputs/gpu_assets
.venv/bin/python tools/build_gpu_course.py --source outputs/gpu_assets --out outputs/course_assets
```

4. 从Release下载并解压`A1_course_checkpoint.zip`至`outputs/model`，其内部有`checkpoint/`。GPU评估：

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl python tools/evaluate_gpu_course.py \
  --assets outputs/course_assets --checkpoint outputs/model/checkpoint \
  --out outputs/course_eval --protocol holdout --heading-feedback
```

输出8回合`evaluation.json`与`trajectories.npz`；目录须不存在，避免覆盖。去掉`--heading-feedback`是不同控制条件。GPU浮点/依赖平台差异可能使轨迹变化，不承诺逐位相同或任何机器都8/8。没有GPU时可查看公开指标与预录视频。

## 训练入口

```bash
# GPU平地从随机参数训练；约30M控制样本，不能预承诺收敛。
XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl python tools/train_gpu_a1.py \
  --assets outputs/gpu_assets --out outputs/flat_train --terrain flat \
  --batch 1024 --minibatch-size 128 --steps 30000000 --reward-profile locomotion_v2

# 从Release模型继续专门地形训练；恢复参数/normalizer，但Adam重启。
XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl python tools/train_gpu_a1.py \
  --assets outputs/course_assets --out outputs/course_train --terrain course \
  --batch 512 --minibatch-size 64 --steps 30000000 --reward-profile locomotion_v2 \
  --restore outputs/model/checkpoint
```

公开检查点已接受专门训练，上述继续训练不是本轮完整训练历史的等价复跑。本轮从粗糙最终模型续训的实际配置保存在[evidence/course_train30m_s0_v3](evidence/course_train30m_s0_v3)。

## 代码导航与许可

- [`tools/v2`](tools/v2)：V2 / V2.1 单阶段非对称 AC、DreamWaQ 地形解码、10 级地形课程、ONNX 三方对拍导出、基准绘图与视频渲染（详见 [`README_V2.md`](tools/v2/README_V2.md)）。
- [`deploy_cpp`](deploy_cpp)：V2 / V2.1 零堆分配 C++17 ONNX Runtime + 500 Hz 显式 PD（四象限力矩-转速包络）Sim2Sim 部署代码。
- [`notebooks/v2_colab_runner.ipynb`](notebooks/v2_colab_runner.ipynb)：Colab L4/T4 端到端复现脚本。
- [`docs/v2_results.md`](docs/v2_results.md)：V2 / V2.1 完整实测基准报告（Phase 1–3 数据、V2.1 3-Seed 统计窗口与失败边界）。
- [`src/rma_local`](src/rma_local)：V1 CPU PPO、RMA、训练与评估。
- [`tools/gpu_a1_env.py`](tools/gpu_a1_env.py)、[`gpu_course_env.py`](tools/gpu_course_env.py)：V1 GPU任务适配。
- [`train_gpu_a1.py`](tools/train_gpu_a1.py)、[`evaluate_gpu_course.py`](tools/evaluate_gpu_course.py)：V1 训练和完整穿越评估。
- [`gpu_checkpoint.py`](tools/gpu_checkpoint.py)：Brax nullable initializer恢复兼容修复。
- [`tests`](tests)：GAE终止/timeout、历史状态、随机化及地形契约。
- [`evidence`](evidence)：公开测量记录；个人绝对路径替换为占位符，指标未改写。

本仓库为从本地开发项目整理的公开快照，不包含私有机器路径、完整缓存或原本地Git历史。原始研究记录中的`<GPU_WORKSPACE>`等为去标识化占位符；按上面的公开入口复跑，无需创建同名目录。历史报告中的未发布产物以文字说明保留。

原创部分按[MIT](LICENSE)发布；上游改写保留其独立许可证和版权。机器人资产从MuJoCo Menagerie获取，Playground和legged_gym的许可见[licenses](licenses)。V2.1 地形与 OOD 基准已完成 3-Seed 评估，但仿真结果仍不代表自主导航、真机部署或完整论文复现。
