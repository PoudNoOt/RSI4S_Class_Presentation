# MAT_05 科研智能体与双记忆库

用 RSI4S-Bench 的 Task 和 Meta 预测上转换纳米颗粒的发光强度。Task 实施修改，宿主自动训练和验证。Meta 结合执行轨迹、评测结果和记忆判断改动效果，决定是否获取标签并提出下一轮修改方案。最终由 Meta 选择一个验证合格的模型。

默认运行 **40 轮 Task（T00–T39）**，中间有 39 次 Meta 指导，最后由 M-final 选模。每次实验有独立的 **Run Memory Bank**。同一科研任务下的后续实验可以复用 **Shared Task Memory Bank** 里的经验。[设计与验收规则](docs/memory-bank.md)

## 运行

在 Ubuntu 24.04 或 WSL2 的 Ubuntu 终端中进入仓库目录。首次安装需要联网。运行环境需要 Linux x86-64、支持用户命名空间的内核、Bubblewrap 和 libseccomp。安装依赖后可用普通用户运行实验。

```bash
# 首次使用且缺少系统依赖时
sudo apt update
sudo apt install python3.12-venv curl bubblewrap libseccomp2

# 复现示例，无需密钥
bash start.sh check

# 启动 40 轮实验，Task 和 Meta 默认共用本地 Qwen3-8B BF16
bash start.sh run

# 用 3 轮检查 T01 到 T02 的记忆交接，读取共享库但不发布
bash start.sh run --rounds 3 --no-publish
```

首次启动会建立 Python 环境，并从 [ModelScope](https://modelscope.cn/datasets/purshow/RSI4S-Bench/files) 下载 MAT_05 分卷、索引和官方解包工具。普通用户的默认目录为 `~/.local/share/mat05-starter/`。原有 root 启动方式继续使用 `/opt/mat05-starter/`。可用 `MAT05_HOME` 指定当前用户可写的专用目录。已有数据时，使用 `MAT05_BUNDLE=/path/to/rsi4s_task48 bash start.sh check`，目录中应有 `packages/` 和 `sources/`。

`run` 先用示例 T00 检查环境，再启动独立实验，使用本地 Qwen3-8B BF16。显式指定 `--model deepseek-flash` 时才会提示输入 API Key 并产生 API 费用。默认研究预算按每轮 900 秒计算，**40 轮共用 36,000 秒（10 小时）**。用 `--seconds` 指定整场研究的总预算，`--rounds` 可设为 1–40。预算耗尽或运行失败时可能提前结束，实际轮数以 `summary.json` 为准。安装、启动检查和最终只读选模另计。最终选模没有独立硬时限。

本地推理使用 `/data1/users/sxp/sxp/modal/Qwen3-8B` 和 `/data1/users/sxp/.conda/envs/modal/bin/python`。Task 和 Meta 共用一个进程，每次独立传入消息。默认自动选择空闲 GPU，也可用 `--llm-gpu 1` 指定。启动时检查至少 21 GiB 可用显存，运行时显存占用随上下文长度增加。

加载 Qwen3-8B 时启用两倍 YaRN，输入和输出共用 **65,536 个 token**。关闭思考模式，按贪心解码。每次最多输出 4,096 个 token，输入超过 61,440 个 token 时，输出上限缩减为剩余的上下文空间。实际配置记录在本次运行的 `calls/model_limits.json`。

推理遇到 CUDA 显存不足时，worker 释放缓存并报告本次输入长度、输出上限和可用显存。启用历史归档时，宿主在当前阶段最多重试一次，将历史归档阈值收紧到 24,000 字符，保留最近约 12,000 字符及完整的最新对话。原始记录仍可按 ID 读取。相关事件为 `local_qwen_oom` 和 `local_qwen_history_reduced`。

科学模型评测默认使用 CPU。如果需要单独使用 NVIDIA 卡进行评测，先为 Python 3.12 环境安装[依赖](runtime/requirements.txt)与 CUDA 版 PyTorch，确保 `nvidia-smi` 可用，再运行 `MAT05_PYTHON=/opt/your-env/bin/python bash start.sh run --gpu 0`。示例的树模型仍使用 CPU。

## Bubblewrap 隔离

每次 Agent 执行、工具调用、拟合和预测都启动独立的 `bwrap` 进程。运行器隔离用户、挂载、PID、网络、IPC 和 UTS 命名空间，清空继承的环境变量，并用 seccomp 限制系统调用。命令退出时，内核清理同一 PID 命名空间内的剩余进程。宿主继续检查超时、输出大小和进程树内存。

| 阶段 | 只读输入 | 可写目录 |
| --- | --- | --- |
| Task 与 Meta | Task 通过工具读取模型和允许的样本。Meta 可读获准的历史、版本和产物 | Task 用 `write_model` 保存模型。Meta 可编辑开发副本 |
| 模型拟合 | 已授权的训练记录和输入格式样例 | 拟合工作区 |
| 冻结预测 | 无标签验证输入、模型代码和权重 | `output/` 和 `.tmp/` |

API 密钥、组织方私有标签和共享记忆数据库由宿主管理。CPU 模式不挂载 NVIDIA 设备。GPU 模式只挂载指定设备及所需的驱动节点。若 `bwrap` 缺失或系统拒绝创建命名空间，运行会停止。可先运行 `bwrap --version`，再通过 `bash start.sh check` 验证隔离和历史样例。预检报告位于启动器输出的工作目录下 `provenance/<实验 ID>/preflight/environment.json`。如果系统拒绝创建用户命名空间，请检查服务器的 Bubblewrap 和 AppArmor 配置。

## 基线与失败恢复

正式实验的 T00 启动时，宿主按区域数量分层，用固定种子 0 将 D0 的 557 条记录划为 457 条训练、100 条验证。宿主将 [Demo 回归模型](example/T00.py) 写入工作区的 `model.py`。T00 可以保留或修改这份代码，交接后宿主评测最终版本 `T00-A0`。保留原版时记录 `baseline_source=example_initial`，改写后记录 `task_generated`。

**Task 负责实施修改。** 后续 Task 读取上一轮记忆和 Meta 策略，通过 `read_model` 查看代码，使用 `write_model` 保存完整源码。它可以改写特征提取、训练逻辑、回归器和预测函数。结束时说明具体修改或沿用原因。Task 的工具权限限于读写模型、查看证据和实施数据相关指令。

**宿主负责训练和验证。** Task 正常结束或提交有效的标签申请后，宿主保存一份快照，自动执行一次拟合、预测和评分。多次编辑只评测最终版本。训练和验证计入本轮预算。Task 无需调用 `evaluate`。

**Meta 负责判断效果。** 每轮自动提供 `model_diff`、`task_trace`、`task_execution` 和实测评分或错误。T00 对照 Demo，后续轮次对照实际继承的模型。代码差异预览上限为 8 KiB，`truncated=true` 表示有截断。常规 Meta 和 M-final 均可用 `read_artifact` 指定产物 ID 和 `path="model.py"` 读取完整源码。

宿主在训练前核对模型策略所需的 Python 语法树变化，空行和注释变化不计入。已有 `features` 函数时，特征策略还须改变该函数或它引用的函数和全局变量。选样策略要求训练集变化，组合策略要求模型和训练集都变化。验证策略可以复测已有模型。旧模型复测时，宿主按实测结果填写记忆中的改动和采纳状态。

训练光谱以 JSON 列表读入。用布尔掩码筛选波段前，先将波长和强度都转换为 NumPy 数组。

T00 写模型或解析工具请求累计失败两次、达到调用上限或遇到可恢复的推理中断时，宿主在剩余预算内运行当前已保存的版本作为兜底。模型回复解析错误也会计入失败。连续两次出现相同错误时提供修复提示，连续三次相同错误或单阶段累计五次错误时停止重试。

每轮 Task 最多使用 40 次模型调用或 600 秒，常规 Meta 最多使用 30 次调用或 300 秒，先到为准。各阶段共享总预算。评测失败、达到阶段上限或进程异常时，宿主记录简要错误。只要还有轮次和预算，Meta 就能根据错误提出修改方案。

例如 T01 未获得有效评分时，M01 可以直接调用 `plan_next`，用 `basis` 说明故障，用 `strategy` 给出修改步骤。宿主优先将失败快照交给 T02 修复，Meta 也可以选择其他父版本。修复计划沿用原策略和起点，`task_execution.required_action` 记录实际验收的动作。连续修复时仍须满足原要求并获得有效评分，才计入 `recovered_rounds`。只有通过验证的产物才可用于最终选模。如果 Meta 进程崩溃或达到重试上限，宿主保留已核验的 Task 版本并提供修复步骤。

本地推理进程退出后，后续需要推理的阶段可在预算内重启一次，并核对模型配置。研究预算耗尽、不可恢复的服务故障或用户中断会结束研究。没有合格模型时，宿主直接记录 `no_submission`。

## 双记忆库

| 记忆库 | 写入与读取 | 默认位置 |
| --- | --- | --- |
| Run Memory Bank | Meta 总结每轮实测结果，宿主核对分数、产物、成本和父版本。下一轮 Task 直接读取最近一条记忆和新策略 | 本次 `Run` 目录下的 `run_memory.sqlite` |
| Shared Task Memory Bank | 启动时固定共享版本，实验结束后筛选并发布。单次结果为候选，多次独立验证后可标为已验证 | `~/.local/share/mat05-starter/memory/MAT_05.sqlite` |

Meta 先使用 `write_run_memory` 总结上一轮，读回最近一条及最多两条历史经验，再查看最多三条共享经验。随后用 `plan_next` 提交建议、预期变化、采纳的经验和依据。空的 `shared_memory_id` 等同于省略，非空 ID 必须来自本次检索。Task 收到上一轮完整记忆及这条策略。M-final 在 `finish_experiment` 中提交末轮总结，宿主在选模完成后保存。两个库各有独立的三条上限。

实验内库保留首个有效基线、同条件最优记录、误差变化至少 5% 的尝试和异常案例。其他轮次仍可在下一轮交接时读取。共享库另外核对证据和复用条件，按科研问题、起始条件和实际改动合并。原始运行记录和各轮记忆在 `records/` 与 `memory_records/`，读写和决策记录在 `events.jsonl`，启动快照及发布版本在 `memory.json`。

| 参数 | 用途 |
| --- | --- |
| `--memory-mode both` | 默认开启两个库 |
| `--memory-mode run` | 仅使用实验内库 |
| `--memory-mode off` | 关闭双库，沿用原框架历史 |
| `--no-publish` | 读取启动快照，禁止将本场实验发布到共享库 |
| `--memory-snapshot N` | 指定共享库版本用于对照，自动禁止发布。版本 0 为空库 |
| `--memory-root DIR` | 指定跨实验共享库目录。不同研究或数据划分可使用独立目录 |

## 离线测试

在仓库根目录运行以下命令。测试用模拟模型和评分器走完整 40 轮调度，并检查入库门槛、快照隔离和反例。无需密钥、数据或 GPU。Linux 上还会实际启动 Bubblewrap 检查挂载、命名空间及超时清理。Windows 上仅运行命令构造和离线逻辑测试。实际预测器的检查使用 `bash start.sh check`。

```bash
python -m pip install -r runtime/requirements.txt
python -B -X utf8 -m unittest discover -s tests -v
```

## 读懂示例

`check` 按历史实验的划分和选样规则重新拟合两版示例模型。两版都已修正球壳体积，使用同一批 100 条验证记录。指标为 MSE × 1000，越低越好。

| 阶段 | 代码 | 预期结果 |
| --- | --- | --- |
| T00 | [初始模型](example/T00.py) | 从 557 条初始样本中按区域数量分层，457 条用于训练，验证分数约 112.88。 |
| M00 | [当时的提示词修改](example/M00.patch) | 按区域数量和掺杂元素组合，从 Q 池获取 808 条标签。 |
| T01 | [后续模型](example/T01.py) | 使用 1,265 条训练记录和两个加权回归器，验证分数约 57.58。 |

M00.patch 保留历史原文，其中的 115.07 是修正体积前的记录。补丁供阅读，启动时不自动应用。两轮的训练数据和模型均有变化，原实验选权重时参考了验证结果。这些分数仅用于开发和复现，不能单独估计 Meta 的贡献。全程不开放独立 Test。

`run` 中的模型与标签选择由 Agent 决定。T00 之后，Task 可以调整内部验证集。每次启动会复制当前代码到新的 Linux 工作目录。终端打印的 `Run` 路径下可查看以下文件。

- `summary.json` 的 `failure_records` 汇总出错阶段、简要原因和后续修复方案。`recovered_rounds` 统计收到修复方案后正常完成并取得有效评分的轮次。原失败轮次仍列在 `incomplete_rounds`。用 `research_status` 和 `attempted_task_runs` 判断调度是否走到末轮。
- `summary.json` 的 `valid_rounds` 统计有合格评分的轮次，`autonomous_rounds` 统计正常完成且本轮 Task 和前置 Meta 均未使用兜底的轮次。`fallback_count` 统计兜底阶段数，`fallback_stages` 记录阶段、来源和原因。
- `summary.json` 的 `host_evaluation_rounds` 统计宿主评测获得有效评分的轮次。每轮的 `task_execution` 分别记录策略执行和评测状态，以及父产物、评测产物、模型和数据变化。只有各轮通过执行检查、Meta 完成有效选模且运行无错误时，才以 `completed` 和退出码 0 结束。
- `reused_model_rounds` 和 `reused_model_count` 单独记录沿用父模型的轮次和数量。对应事件为 `model_reused`。模型和数据均相同时，保留评分供复核，跳过改善率和共享经验统计。
- `pool_audit.json` 记录 D0 和 Q 的样本与分组交集。各次拟合前在 `sessions/T*/attempts/*/replay/membership_audit.json` 记录实际训练集和验证集的交集。重复样本、缺失标识或跨集合重叠会阻止拟合。自动复用时沿用原审核结果。审计仅覆盖主机拟合输入，无法排除研究期间基于验证反馈的调参。
- `versions/` 记录代码修改，`sessions/` 记录各轮工具调用、模型与评分。请勿将运行目录、凭据或数据一起打包。

## 从哪里改

[Task](agent/task/prompt.txt) 和 [Meta](agent/meta/prompt.txt) 的 `entry.py` 与 `tools.py` 定义流程和工具。默认固定 Meta，允许它修改 Task。使用 `--mode coevolve --rounds 3` 可以允许 Meta 更新自身。

[输出约定](runtime/benchmarks/naturebench_active/adapters/nanoparticle.py) 要求每条记录返回一个 `{"target": 数值}`。目标为 `log10(100 + I)`，I 为光谱中满足 `300 < |x| < 450` 的 y 之和。预测时只有结构信息。球壳的体积为 `4π/3 × (外半径³ − 内半径³)`，最内层的内半径为 0。

## 来源与许可

基于 [RSI4S-Bench 08b2f29](https://github.com/PKU-YuanGroup/RSI4S/tree/08b2f294d8b8e77dd1fe57a6c25ef98cbf00ff8b)，保留原版 Agent 核心流程，精简任务提示与工具，适配本地运行、MAT_05 审计和完成判定。原版四小时配置见 [naturebench_active_4h.json](https://github.com/PKU-YuanGroup/RSI4S/blob/08b2f294d8b8e77dd1fe57a6c25ef98cbf00ff8b/configs/naturebench_active_4h.json)。

代码附 [MIT 许可](licenses/LICENSE)。以下四个文件在上游标注为改编自 [HyperAgents](https://github.com/facebookresearch/HyperAgents/tree/59a68f672dfb92c74aeb7e61535d776fb36e172d)，适用 [CC BY-NC-SA 4.0](licenses/HYPERAGENTS-LICENSE.md)。

- [agent/shared/protocol.py](agent/shared/protocol.py)
- [agent/meta/toolkit/bash.py](agent/meta/toolkit/bash.py)
- [agent/meta/toolkit/editor.py](agent/meta/toolkit/editor.py)
- [agent/task/toolkit/bash.py](agent/task/toolkit/bash.py)

数据遵循原数据集条款。
