# MAT_05 Starter Kit

用 RSI4S-Bench 的 Task 和 Meta 预测上转换纳米颗粒的发光强度。Task 写模型、运行和验证。Meta 阅读实验记录，决定是否获取标签、如何修改下一轮 Task，最后从验证合格的模型中选择一个。

## 运行

使用 Ubuntu 24.04 或 WSL2 的 Ubuntu 终端，进入解压目录。首次安装需要联网。沙箱要求 Linux x86-64、Landlock ABI ≥ 3 和 seccomp。启动器通过 sudo 分配隔离用户，Agent 生成的代码在受限环境中运行。

```bash
# 首次使用且缺少系统依赖时
sudo apt update
sudo apt install python3.12-venv curl libseccomp2

# 复现示例，无需密钥
sudo bash start.sh check

# 启动新实验，按提示输入自己的 DeepSeek API Key
sudo bash start.sh run
```

首次启动会建立 Python 环境，并从 [ModelScope](https://modelscope.cn/datasets/purshow/RSI4S-Bench/files) 下载 MAT_05 分卷、索引和官方解包工具。环境和数据缓存在 `/opt/mat05-starter/`。已有数据时，使用 `sudo env MAT05_BUNDLE=/path/to/rsi4s_task48 bash start.sh check`，目录中应有 `packages/` 和 `sources/`。

`run` 先用示例 T00 检查环境，再启动独立的实验，调用 `deepseek-flash`，会产生 API 费用。密钥不回显、不写入配置文件。默认两轮 Task 与中间的 Meta **共用 1,800 秒研究时间**，可通过 `--seconds` 调整。安装、启动检查和最终只读选模另计。沿用原版的故障时间补偿和选模规则，最终选模无独立硬时限，整次运行可能超过半小时。

默认无需显卡。使用 NVIDIA 卡时，先为 Python 3.12 环境安装[依赖](runtime/requirements.txt)与 CUDA 版 PyTorch，确保 `nvidia-smi` 可用，再运行 `sudo env MAT05_PYTHON=/opt/your-env/bin/python bash start.sh run --gpu 0`。示例的树模型仍使用 CPU。

## 读懂示例

`check` 按历史实验的划分和选样规则重新拟合两版示例模型。两版都已修正球壳体积，使用同一批 100 条验证记录。指标为 MSE × 1000，越低越好。

| 阶段 | 代码 | 预期结果 |
| --- | --- | --- |
| T00 | [初始模型](example/T00.py) | 从 557 条初始样本中按区域数量分层，457 条用于训练，验证分数约 112.88。 |
| M00 | [当时的提示词修改](example/M00.patch) | 按区域数量和掺杂元素组合，从 Q 池获取 808 条标签。 |
| T01 | [后续模型](example/T01.py) | 使用 1,265 条训练记录和两个加权回归器，验证分数约 57.58。 |

M00.patch 保留历史原文，其中的 115.07 是修正体积前的记录。补丁供阅读，启动时不自动应用。两轮的训练数据和模型均有变化，原实验选权重时参考了验证结果。这些分数仅用于开发和复现，不能单独估计 Meta 的贡献。全程不开放独立 Test。

`run` 中的划分、模型与标签选择由 Agent 重新决定。每次启动会复制当前代码到新的 Linux 工作目录。终端打印的 `Run` 路径下可查看以下文件。

- `summary.json` 的 `task_rounds` 列出每轮有效模型。只有每轮正常结束且各有至少一个验证通过的模型、Meta 完成有效选模、运行无错误，才以 `completed` 和退出码 0 结束。即使保留了早期模型，后续轮次没有有效分数仍会报告未完成。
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
