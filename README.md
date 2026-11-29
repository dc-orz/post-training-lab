# 在 Mac 上给 Qwen 做第一次后训练

目标是让 Qwen2.5-0.5B 读一段工具重试记录，给出最终状态和尝试次数。先看模型原本怎样回答，再用同一批题检查监督微调（SFT）改变了什么。

## 1. 看一条训练样本

在这个目录打开终端。第一条 Python 命令会在 Apple GPU 上计算 1 + 2。第二条只用 Python 标准库，生成三份 JSONL，并打印一个完整样本。

```sh
python3 -c 'from importlib.metadata import version; import mlx.core as mx; mx.set_default_device(mx.gpu); print("MLX", version("mlx"), "mlx-lm", version("mlx-lm"), mx.default_device(), mx.add(mx.array(1), mx.array(2)).item())'
python3 prepare_data.py
```

每行有三条消息。system 定义任务，user 给按时间排序的尝试记录，assistant 给训练用的标准答案。自己遮住最后一条，用前两条推导答案。生成器固定随机种子，三种结果各占三分之一。240 条训练样本用于更新参数，36 条验证样本用于调试，60 条测试样本留作最终对照。不同集合使用不同的工具名，记录格式相同。

## 2. 让原始模型做题

第一次用模型会下载约 1 GB 的公开权重。先用六道验证题看原始回答。脚本逐条保留输入、标准答案、实际输出和得分。

```sh
python3 evaluate.py --split valid --limit 6 --output runs/base-preview.jsonl
```

读前两道题的输出，分别判断它是否能解析为 JSON、字段和类型是否合规、两个字段的值是否都正确。贪心解码和最多 64 个新 token 对所有模型一致。

## 3. 用正确示范训练 LoRA

```sh
python3 -m mlx_lm lora --config sft.yaml
python3 evaluate.py --split valid --limit 6 --adapter-path adapters/sft --output runs/sft-preview.jsonl
```

配置在最后 16 层的注意力 Q、V 投影上训练 rank 8 的 LoRA。基座权重被冻结，训练结果在 `adapters/sft`。每步读 4 条，120 步约相当于看两遍训练集。`mask_prompt: true` 让模型根据题面预测回答，只在回答及其结束标记等模板尾部上计算损失。观察训练 loss、验证 loss、每秒 token 数和内存峰值，再读同样六道题的两版输出。

如需在新的 Python 环境安装依赖，可运行以下命令。后续步骤使用激活后的 Python。

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install 'mlx-lm[train]==0.31.3'
```

## 4. 对照答案结束符，再验收

第一版训练的回答以 `<|im_end|>` 为结束标记。对照版本只把最终助手回答的这个标记换成基座模型的 `<|endoftext|>`。两版共用题面、数据、训练配置和评测脚本。基座快照为 `Qwen/Qwen2.5-0.5B@060db6499f32faf8b98477b0a26969ef7d8b9987`。本次使用 Python 3.12.10、MLX 0.32.0、MLX-LM 0.31.3。

在新机器上，先下载同一版基座，再准备模板。脚本将本地模型文件链接到 Hugging Face 缓存。

```sh
hf download Qwen/Qwen2.5-0.5B --revision 060db6499f32faf8b98477b0a26969ef7d8b9987
python3 prepare_native_eos.py
```

仓库已保存两版适配器，可直接运行下面的评测。要从头复现对照训练，可运行：

```sh
python3 -m mlx_lm lora --config sft.yaml --model models/qwen-base-native-eos --adapter-path adapters/sft-native-eos
```

用验证集选定训练配置后，分别在完整测试集上运行三个版本。

```sh
python3 evaluate.py --split test --output runs/base-test.jsonl
python3 evaluate.py --split test --adapter-path adapters/sft --output runs/sft-test.jsonl
python3 evaluate.py --split test --adapter-path adapters/sft-native-eos --output runs/sft-native-eos-test.jsonl
```

| 60 条留出测试记录 | 开头 JSON 的两个字段均正确 | 整段回答严格通过 |
|---|---:|---:|
| Base | 0 | 0 |
| 第一版 SFT | 60 | 0 |
| 原生结束符 SFT | 60 | 60 |

第一版 SFT 在所有正确答案后都继续生成了文本。逐题输入、输出、目标和严格评分保存在 `runs/*-test.jsonl`，训练日志在同一目录。测试使用新工具名，覆盖相同的两种记录格式和 1–4 次尝试。

## 5. 为 DPO 采样偏好对

这轮只做推理。使用训练侧的工具名另造 24 道重试题，包含两种日志格式和 `failed`、`recovered` 两类结果。12 道保持 2–4 次尝试，12 道延长到 5–7 次。最终版 SFT 对每题采样 4 个回答，temperature 为 0.8，top-p 为 0.95。

```sh
python3 sample_preferences.py
```

查看 `runs/preference-pilot/candidates.jsonl` 中的实际回答和严格评分。对同一道题，脚本取第一条正确回答作为 `chosen`，取第一条 JSON 字段合规但结论或次数错误的回答作为 `rejected`，将两者与共同的 `prompt` 保存到 `pairs.jsonl`。每题最多留一对。全对说明这次采样缺少反例，全错则缺少正例。即使没配成对，候选记录也会保留，方便判断下一批训练数据该如何构造。偏好对采用 [TRL 对话偏好数据格式](https://huggingface.co/docs/trl/dataset_formats)。

## 6. 比较一对答案并做一次 DPO 更新实验

这批采样中，短题 48 个回答全对，长题 48 个回答全部把次数写成 4。对长题，用日志给出的标准答案作正例，每题取一个真实错答作反例，共得到 12 对。

```sh
python3 build_reference_pairs.py
python3 train_dpo.py
```

第二条命令加载原生结束符版 SFT 适配器，根据次数和状态分层，每组各取一种日志格式用于训练，另一种用于验证。两边各 6 对。对同一道题，脚本累加各个回答 token 的条件 log 概率（含原生 EOS），求出正例和反例的分差。初始 SFT 分差预先计算并固定。用标准 sigmoid DPO loss 优化现有 LoRA，默认 `beta=0.1`、学习率 `2e-5`、4 轮、共 24 步。

训练前后，`rank` 统计模型给正例更高分的验证题数，`correct` 统计同一批验证题自由生成并严格答对的题数。输出适配器和逐题记录在 `adapters/dpo-pilot/`。这 6 道验证题来自同一次数据采集，后续另取独立长题检验计数，并复查 4 次尝试的题是否退化。

## 7. 独立评测长题和四次尝试的回退

偏好训练中的每个反例都写了 `attempts: 4`。本轮构造 16 组新日志，每组固定工具、格式和最后一条事件，只在结尾前逐次插入失败记录，得到实际次数为 4、5、6、7 的四道题。两个适配器用相同的贪心解码独立完成全部 64 道题。输出表按真实次数比较严格通过数，同时列出哪些分组出现错转对、对转错。

```sh
python3 evaluate_dpo_holdout.py
```

题目和两个版本的逐题回答保存在 `runs/dpo-holdout/`。先看真值为 4 时两个模型输出的次数分布，再比较长题。计数正确但状态错误仍会被判为整题失败。

## 8. 让尝试次数 4 同时出现在正确和错误回答中

原偏好数据的 1 轮 DPO 在 64 道诊断题上格式合规 64/64、整题正确 0/64。4 轮版本分别为 49/64 和 16/64。两个版本在真实次数为 4 的题上均为 0/16。

从同一份 SFT 适配器开始，保留原来的 6 对长题。为每对长题再构造一个短题，只留下前三次失败及最后一次尝试。状态相同，真实次数变成 4，原来两个回答的好坏顺序由此对调。短题反例是为对照而构造的。这样，每个候选回答在一题中是正例，在另一题中是反例。扩充后的 12 对训练 2 轮，和原 6 对训练 4 轮一样，均为 24 步。两种配方对原长题的曝光次数分别为 2 次和 4 次。

```sh
python3 train_dpo.py --balance-four --epochs 2
python3 evaluate_dpo_holdout.py --compare-adapter adapters/dpo-balanced-four
```

实际参与更新的偏好对保存在 `adapters/dpo-balanced-four/train_pairs.jsonl`。先对比真值为 4 的 16 题和真值为 5–7 的 48 题，再用新题做最终验收。

## 9. 对照完整正确回答的监督损失

均衡数据上的纯 DPO 在 64 道诊断题中产出 60 条可解析 JSON，4 条字段合规，3 条整题正确。固定上述 12 对数据、同一个 SFT 起点和相同的 24 步更新，添加正例回答 token 的平均负对数似然，权重为 1，范围包含原生 EOS。

```sh
python3 train_dpo.py --balance-four --epochs 2 --with-sft
python3 evaluate_dpo_holdout.py --compare-adapter adapters/dpo-balanced-four-sft
```

复测时先比 `schema` 是否超过 4/64，再看计数为 4 和计数为 5–7 的严格正确数。新日志记录组合损失，两种目标的 loss 绝对值不可直接用于比较模型表现。

## 10. 用新题验收最终候选

在反复用于诊断的 64 道题上，DPO+SFT 的字段合规率为 64/64，整题正确数为 41/64。固定本次适配器后，脚本使用新种子构造 16 组日志，每组包含 1–7 次尝试的七道题。首次即成功时，标准状态为 `ok`。SFT 和最终候选分别在同样的 112 条输入上自由生成，沿用贪心解码和严格评分。

```sh
python3 evaluate_dpo_holdout.py --final
```

在 `runs/dpo-final/` 查看新题与两份逐题记录。1–3 次用于检查基础能力回退，4 次用于检查能否正确输出原先常被惩罚的数字，5–7 次用于验收长题提升。与 64 题诊断集比较时要对齐次数范围。

最终 112 题中，SFT 严格通过 64 题，DPO+SFT 通过 79 题。按真实次数 1–7 拆开，后者依次通过 16、16、0、16、4、14、13 题，每组各 16 题。5–7 次的题有 31 道从错变对，3 次的 16 道题全部从对变错，预测均为 4。

模型、Mac 训练参数与训练目标可参考 [Qwen 模型卡](https://huggingface.co/Qwen/Qwen2.5-0.5B)、[MLX LoRA 文档](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md)、[DPO 原论文](https://arxiv.org/abs/2305.18290) 和 [Tülu 3 论文](https://arxiv.org/abs/2411.15124)。
