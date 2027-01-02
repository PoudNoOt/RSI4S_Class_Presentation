# MAT_05 科研智能体与双记忆库

在 RSI4S-Bench 上预测上转换纳米颗粒的发光强度。Meta 提出科研假设，指定执行者和标签预算。Data 编辑数据处理与特征代码、从 Q 池选样。Task 编辑回归模型。宿主合并代码并训练、验证一次，Meta 根据实测结果决定下一步，最后选择验证合格的模型。

默认运行 **40 轮实验（T00–T39）**，中间有 39 次 Meta 指导，最后按有效候选数量进入选模流程。每次实验有独立的 **Run Memory Bank**。同一科研任务下的后续实验可以复用 **Shared Task Memory Bank** 里的经验。[设计与验收规则](docs/memory-bank.md)

## 运行

在 Ubuntu 24.04 或 WSL2 的 Ubuntu 终端中进入仓库目录。首次安装需要联网。运行环境需要 Linux x86-64、支持用户命名空间的内核、Bubblewrap 和 libseccomp。安装依赖后可用普通用户运行实验。

```bash
# 首次使用且缺少系统依赖时
sudo apt update
sudo apt install python3.12-venv curl bubblewrap libseccomp2

# 复现示例，无需密钥
bash start.sh check

# 启动 40 轮实验，三个智能体默认共用本地 Qwen3-8B BF16
bash start.sh run

# 用 3 轮检查 T01 到 T02 的记忆交接，读取共享库但不发布
bash start.sh run --rounds 3 --no-publish
```

首次启动会建立 Python 环境，并从 [ModelScope](https://modelscope.cn/datasets/purshow/RSI4S-Bench/files) 下载 MAT_05 分卷、索引和官方解包工具。普通用户的默认目录为 `~/.local/share/mat05-starter/`。原有 root 启动方式继续使用 `/opt/mat05-starter/`。可用 `MAT05_HOME` 指定当前用户可写的专用目录。已有数据时，使用 `MAT05_BUNDLE=/path/to/rsi4s_task48 bash start.sh check`，目录中应有 `packages/` 和 `sources/`。

`run` 先用示例 T00 检查环境，再启动独立实验，使用本地 Qwen3-8B BF16。显式指定 `--model deepseek-flash` 时才会提示输入 API Key 并产生 API 费用。默认研究预算按每轮 900 秒计算，**40 轮共用 36,000 秒（10 小时）**。用 `--seconds` 指定整场研究的总预算，`--rounds` 可设为 1–40。预算耗尽或运行失败时可能提前结束，实际轮数以 `summary.json` 为准。安装、启动检查和最终只读选模另计。最终选模没有独立硬时限。

本地推理使用 `/data1/users/sxp/sxp/modal/Qwen3-8B` 和 `/data1/users/sxp/.conda/envs/modal/bin/python`。三个智能体共用一个进程，每次独立传入消息。默认自动选择空闲 GPU，也可用 `--llm-gpu 1` 指定。启动时检查至少 21 GiB 可用显存，运行时显存占用随上下文长度增加。

加载 Qwen3-8B 时启用两倍 YaRN，输入和输出共用 **65,536 个 token**。关闭思考模式，按贪心解码。每次最多输出 4,096 个 token，输入超过 61,440 个 token 时，输出上限缩减为剩余的上下文空间。实际配置记录在本次运行的 `calls/model_limits.json`。

推理遇到 CUDA 显存不足时，worker 释放缓存并报告本次输入长度、输出上限和可用显存。启用历史归档时，宿主在当前阶段最多重试一次，将历史归档阈值收紧到 24,000 字符，保留最近约 12,000 字符及完整的最新对话。原始记录仍可按 ID 读取。相关事件为 `local_qwen_oom` 和 `local_qwen_history_reduced`。

科学模型评测默认使用 CPU。如果需要单独使用 NVIDIA 卡进行评测，先为 Python 3.12 环境安装[依赖](runtime/requirements.txt)与 CUDA 版 PyTorch，确保 `nvidia-smi` 可用，再运行 `MAT05_PYTHON=/opt/your-env/bin/python bash start.sh run --gpu 0`。示例的树模型仍使用 CPU。

## Bubblewrap 隔离

每次 Agent 执行、工具调用、拟合和预测都启动独立的 `bwrap` 进程。运行器隔离用户、挂载、PID、网络、IPC 和 UTS 命名空间，清空继承的环境变量，并用 seccomp 限制系统调用。命令退出时，内核清理同一 PID 命名空间内的剩余进程。宿主继续检查超时、输出大小和进程树内存。

| 阶段 | 只读输入 | 可写目录 |
| --- | --- | --- |
| 智能体 | Data 和 Task 可以读取模型。Data 可读取训练样本和候选输入，Meta 可查历史与产物 | Data 与 Task 各自编辑一个代码段。Meta 可编辑开发副本 |
| 模型拟合 | 已授权的训练记录和输入格式样例 | 拟合工作区 |
| 冻结预测 | 无标签验证输入、模型代码和权重 | `output/` 和 `.tmp/` |

API 密钥、组织方私有标签和共享记忆数据库由宿主管理。CPU 模式不挂载 NVIDIA 设备。GPU 模式只挂载指定设备及所需的驱动节点。若 `bwrap` 缺失或系统拒绝创建命名空间，运行会停止。可先运行 `bwrap --version`，再通过 `bash start.sh check` 验证隔离和历史样例。预检报告位于启动器输出的工作目录下 `provenance/<实验 ID>/preflight/environment.json`。如果系统拒绝创建用户命名空间，请检查服务器的 Bubblewrap 和 AppArmor 配置。

## 基线与失败恢复

正式实验的 T00 启动时，宿主按区域数量分层，用固定种子 0 将 D0 的 557 条记录划为 457 条训练、100 条验证。宿主将 [Demo 回归模型](example/T00.py) 写入工作区的 `model.py`。T00 自动评测原版，不调用 Data 或 Task 大模型。历史双智能体流程可用 `--legacy-agents` 对照运行。默认模式固定验证集。

### Meta 调度

Meta 使用 `plan_next` 同时提供研究假设、策略、执行者 `agents` 和本轮标签上限 `label_budget`。不购买标签时省略上限。以下是常用组合。

| action | agents | 允许的操作 |
| --- | --- | --- |
| `features` | `["data"]` | 编辑特征函数或它的依赖，保留回归器 |
| `pipeline` | `["data"]` | 修改标签解析、清洗等预处理，保持官方目标和评分尺度 |
| `model` | `["task"]` | 修改回归器、训练逻辑、集成或预测函数 |
| `features` 或 `pipeline` | `["data","task"]` | Data 先修改数据段，Task 读取合并结果再修改回归器 |
| `labels` | `["data"]` | 仅补充训练样本，设置正整数上限 |
| `combined` | `["data"]` 或 `["data","task"]` | 购买标签并修改数据段或回归器 |
| `repair` | 按故障指定 | 核对原策略及原始父版本，已购买的标签不会重复购买 |

`Dxx` 只在需要 Data 时启动。`Txx` 始终保存本轮交接与评测结果。若未安排 Task，程序继承回归器并跳过 Task 推理。未通过提交检查的版本不训练。两个智能体都能自主写 Python，可用 `old` 和 `new` 精确替换一处，或用 `source` 多行字符串或 `source_lines` 字符串列表完整重写各自的代码段。

**自动交接** 在默认三智能体模式下，第一次通过语法、代码段变化和本轮动作检查的写入直接触发交接，不再等待模型回复结束。多处修改应合并成一次完整的代码段写入。仅选样时，成功购标即交接。Data 同时负责购标和修改代码时，两项均完成才交接。若还需 Task 改预测器，宿主先把 Data 的结果交给 Task，再统一评测。通过交接不代表预测误差已经改善。

**Data** 用 `read_pipeline`、`replace_pipeline_code` 和 `rewrite_pipeline` 管理 `_label_target`、`features` 及辅助函数。画像按区域数和掺杂元素组合统计覆盖度，检查半径、浓度、光谱和重复输入。异常仅标记。宿主按区域数量和掺杂组合汇总验证误差与偏差，仅展示至少 3 条样本的组。小组结果需谨慎解释。

**选样** 由 Data 调用 `select_samples`。每次获批最多执行一批，可用 `exact` 指定 ID、`random` 随机抽样、`stratified` 在区域数与元素组合分层间轮流抽取。支持 `regions`、`element` 和 `seed`。仅可选择未购买且不与验证组重叠的 Q 样本。成功扣费立即生效，后续训练失败也保留数据。修复时仅允许重试之前完全未使用的已批准批次。

**Task** 用 `read_predictor`（兼容 `read_model`）、`replace_model_code` 和 `rewrite_model` 管理回归器。保留 `fit(task, records)`、`predict(model, records)` 和 Data 函数调用。两个代码段共享 `np` 和 `json`。宿主把它们保存为一个可独立评测的 `model.py`，在隔离环境内训练与预测。代码段和语法树核对验证实际编辑，科研假设是否得到支持由 Meta 结合实测结果判断。

局部替换只传 `old` 和 `new`，原文必须唯一匹配。整段重写在 `source` 和 `source_lines` 中选一个，换行会自动规范化。默认只读取各自负责的代码段。调用 `read_full_model` 可查看完整文件，`read_model_interface` 可查看特征调用关系和可识别的回归器。尝试修改另一段会返回 `WRONG_CODE_SECTION`，缺少目标和匹配多处分别返回 `TARGET_NOT_FOUND`、`AMBIGUOUS_TARGET`。两个智能体都能自行编写 Python。修改前后语法树一致时，宿主拒绝写入。修复轮同样检查对应代码段。两次相同请求出现相同错误时，当前阶段提前结束，中间读取文件不会重置计数。Meta 规划失败时，宿主根据已有源码提出具体对照实验，或针对原策略提供修复指令，不新增标签预算。

**Meta 的决策依据**

- `research` 包含默认父版本、可选产物、最近四轮改动与结果、最近可用分组误差及 Q 池覆盖情况。普通规划允许在 `plan_next` 提交合格的 `parent_artifact` 并在 `basis` 写明理由。修复轮继续使用失败快照。
- `operation` 和 `target` 用于识别重复策略。已在训练和预测中调用 `features` 时，单纯要求 Task 再次接入特征会被拒绝。可继续自主修改损失函数、估计器、权重或其他预测逻辑。
- 当有剩余标签预算和候选样本，且连续两轮失败、退化、持平或改善不足 5% 时，下一次常规规划需评估选样。可授权 Data 选样，或在 `sampling_rationale` 中解释暂缓选样的原因。不会自动购买标签。采样仅作用于已有训练集时请明确写出 `existing training data`。
- `summary.json` 同时提供 `latest_valid_artifact` 和 `best_valid_artifact`。最终选模保留 Meta 原始解释 `meta_reason`，宿主单列对应产物的评分和代码改动摘要。

**Meta 负责判断效果。** 每轮自动提供 `model_diff`、`task_trace`、`task_execution` 和实测评分或错误。T00 对照 Demo，后续轮次对照实际继承的模型。代码差异预览上限为 8 KiB，`truncated=true` 表示有截断。常规 Meta 和 M-final 均可用 `read_artifact` 指定产物 ID 和 `path="model.py"` 读取完整源码。

宿主在训练前核对模型策略所需的 Python 语法树变化，空行和注释变化不计入。已有 `features` 函数时，特征策略还须改变该函数或它引用的函数和全局变量。选样策略要求训练集变化，组合策略要求模型和训练集都变化。旧模型复测时，宿主按实测结果填写记忆中的改动和采纳状态。

训练光谱以 JSON 列表读入。用布尔掩码筛选波段前，先将波长和强度都转换为 NumPy 数组。

连续两次出现相同错误时提供修复提示，连续三次相同错误或单阶段累计五次错误时停止重试。

每轮 Data 和 Task 分别最多使用 40 次模型调用或 600 秒，常规 Meta 最多使用 30 次调用或 300 秒，先到为准。各阶段共享总预算。评测失败、达到阶段上限或进程异常时，宿主记录简要错误。只要还有轮次和预算，Meta 就能根据错误提出修改方案。

**修复次数** 每个策略允许首次尝试和最多两轮修复，均计入实验总轮数。两轮修复仍失败且有剩余轮次时，启用 Data 时，宿主默认恢复与最近合格模型使用相同验证集且 MSE×1000 最低的版本，保留已购标签和已发生的费用。Meta 重新总结失败并制定下一项实验。原策略和最后一条修复指令经大小写、空白和末尾句号归一化后不能直接作为新策略提交。系统还比较研究对象、操作和目标，并归一化常见的树参数及 Yb-Er 交互特征描述。重复已耗尽的方案需要在 `basis` 中引用耗尽之后产生的合格产物编号并解释新证据。没有可用版本时明确报告失败。

例如 T01 未获得有效评分时，M01 可以直接调用 `plan_next`，用 `basis` 说明故障，用 `strategy` 给出修改步骤。宿主优先将失败快照交给 T02 修复，Meta 也可以选择其他父版本。修复计划沿用原策略和起点，`task_execution.required_action` 记录实际验收的动作。连续修复时仍须满足原要求并获得有效评分，才计入 `recovered_rounds`。只有通过验证的产物才可用于最终选模。如果 Meta 进程崩溃或达到重试上限，宿主保留已核验的 Task 版本并提供修复步骤。

本地推理进程退出后，后续需要推理的阶段可在预算内重启一次，并核对模型配置。研究预算耗尽、不可恢复的服务故障或用户中断会结束研究。没有合格模型时，宿主直接记录 `no_submission`。

## 双记忆库

| 记忆库 | 写入与读取 | 默认位置 |
| --- | --- | --- |
| Run Memory Bank | Meta 总结每轮实测结果，宿主核对分数、产物、成本和父版本。下一轮获调度的 Data 和 Task 直接读取最近一条记忆和新策略 | 本次 `Run` 目录下的 `run_memory.sqlite` |
| Shared Task Memory Bank | 启动时固定共享版本，实验结束后筛选并发布。单次结果为候选，多次独立验证后可标为已验证 | `~/.local/share/mat05-starter/memory/MAT_05.sqlite` |

Meta 先使用 `write_run_memory` 总结上一轮，读回最近一条及最多两条历史经验，再查看最多三条共享经验。随后用 `plan_next` 提交建议、预期变化、采纳的经验和依据。空的 `shared_memory_id` 等同于省略，非空 ID 必须来自本次检索。获调度的执行者收到上一轮完整记忆及这条策略。基线总结允许 `action=baseline`，后续计划不能以此为动作。没有合格模型时不提交。仅有一个时宿主直接选用（`only_eligible`）。多个候选时 M-final 获得编号、评分和验证集信息，可通过 `finish_experiment` 选模并提交末轮总结。若选模失败，宿主在首个合格候选的同一验证集内按 MSE_x1000 最低、编号升序选取（`host_fallback`），并记录失败原因。两个库各有独立的三条上限。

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

`run` 中的模型与标签选择由 Agent 决定。正式实验固定 T00 的验证集。每次启动会复制当前代码到新的 Linux 工作目录。终端打印的 `Run` 路径下可查看以下文件。

- `summary.json` 的 `failure_records` 汇总出错阶段、简要原因和后续修复方案。`recovered_rounds` 统计收到修复方案后正常完成并取得有效评分的轮次。原失败轮次仍列在 `incomplete_rounds`。用 `research_status` 和 `attempted_task_runs` 判断调度是否走到末轮。
- `events.jsonl` 中的 `automatic_handoff` 表示代码或选样通过交接检查。`strategy_exhausted` 表示已用完修复次数，`strategy_rollback` 给出回退的产物。`summary.json` 的 `exhausted_strategies` 列出触发上限的轮次。回退不会抹去失败轮次，整场状态仍可能是 `incomplete`。
- `records/Dxx.json` 保存 Data 执行轨迹。发生选样时，`sessions/Dxx/selection.json` 保存 ID 清单、策略、随机种子和账本查询编号。
- `sessions/Txx/data_report.json` 保存角色调度、数据处理和回归器版本、特征指纹与探测宽度、训练集哈希和分组误差。基线和购入新标签后附数据画像。相同证据进入本轮记忆的 `data_execution`。
- `summary.json` 的 `valid_rounds` 统计有合格评分的轮次，`autonomous_rounds` 统计正常完成且本轮 Task 和前置 Meta 均未使用兜底的轮次。`fallback_count` 统计兜底阶段数，`fallback_stages` 记录阶段、来源和原因。
- `summary.json` 的 `host_evaluation_rounds` 统计宿主评测获得有效评分的轮次。每轮的 `task_execution` 分别记录策略执行和评测状态，以及父产物、评测产物、模型和数据变化。只有各轮通过执行检查、Meta 完成有效选模且运行无错误时，才以 `completed` 和退出码 0 结束。
- `reused_model_rounds` 和 `reused_model_count` 单独记录沿用父模型的轮次和数量。对应事件为 `model_reused`。模型和数据均相同时，保留评分供复核，跳过改善率和共享经验统计。
- `pool_audit.json` 记录 D0 和 Q 的样本与分组交集。各次拟合前在 `sessions/T*/attempts/*/replay/membership_audit.json` 记录实际训练集和验证集的交集。重复样本、缺失标识或跨集合重叠会阻止拟合。自动复用时沿用原审核结果。审计仅覆盖主机拟合输入，无法排除研究期间基于验证反馈的调参。
- `versions/` 记录代码修改，`sessions/` 记录各轮工具调用、模型与评分。请勿将运行目录、凭据或数据一起打包。

## 从哪里改

参见 [Data](agent/data/prompt.txt)、[Task](agent/task/entry.py) 和 [Meta](agent/meta/research.txt)。Data 与 Task 共用会话驱动，各有独立的工具、目录和上下文。默认固定 Meta，允许它修改 Task。使用 `--mode coevolve --rounds 3` 可以允许 Meta 更新自身。

[输出约定](runtime/benchmarks/naturebench_active/adapters/nanoparticle.py) 要求每条记录返回一个 `{"target": 数值}`。目标为 `log10(100 + I)`，I 为光谱中满足 `300 < |x| < 450` 的 y 之和。预测时只有结构信息。球壳的体积为 `4π/3 × (外半径³ − 内半径³)`，最内层的内半径为 0。

## 来源与许可

基于 [RSI4S-Bench 08b2f29](https://github.com/PKU-YuanGroup/RSI4S/tree/08b2f294d8b8e77dd1fe57a6c25ef98cbf00ff8b)，保留原版 Agent 核心流程，精简任务提示与工具，适配本地运行、MAT_05 审计和完成判定。原版四小时配置见 [naturebench_active_4h.json](https://github.com/PKU-YuanGroup/RSI4S/blob/08b2f294d8b8e77dd1fe57a6c25ef98cbf00ff8b/configs/naturebench_active_4h.json)。

代码附 [MIT 许可](licenses/LICENSE)。以下四个文件在上游标注为改编自 [HyperAgents](https://github.com/facebookresearch/HyperAgents/tree/59a68f672dfb92c74aeb7e61535d776fb36e172d)，适用 [CC BY-NC-SA 4.0](licenses/HYPERAGENTS-LICENSE.md)。

- [agent/shared/protocol.py](agent/shared/protocol.py)
- [agent/meta/toolkit/bash.py](agent/meta/toolkit/bash.py)
- [agent/meta/toolkit/editor.py](agent/meta/toolkit/editor.py)
- [agent/task/toolkit/bash.py](agent/task/toolkit/bash.py)

数据遵循原数据集条款。
