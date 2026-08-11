<!-- filename: transformer-学习总结 -->

# 手搓 Transformer 学习总结

一次会话里从零实现 Transformer，到接真实数据训练中译英模型，再到对比不同规模的效果。以下是完整过程和结果的整理。

## 1. 从零手搓 Transformer

**目标：** 一个能跑、每个模块都有清楚中文注释的最简 Transformer（PyTorch）。

**`simple_transformer.py`** —— 完整照着《Attention Is All You Need》实现：

| 模块 | 作用 |
|---|---|
| `PositionalEncoding` | sin/cos 位置编码，让模型知道 token 的顺序 |
| `MultiHeadAttention` | 缩放点积注意力 + 多头拼接 |
| `PositionwiseFeedForward` | 逐位置的两层全连接 |
| `EncoderLayer` / `DecoderLayer` | 自注意力 / 掩码自注意力+交叉注意力 + FFN，残差连接 + LayerNorm |
| `Encoder` / `Decoder` | 词嵌入 + 位置编码 + N 层堆叠 |
| `make_padding_mask` / `make_causal_mask` | 屏蔽 PAD，屏蔽解码器"偷看未来" |
| `Transformer` | 整合编码器/解码器，含 `greedy_decode` 自回归推理 |

环境：新建了 `.venv` 虚拟环境，装了 `torch`（2.8.0，支持 Apple Silicon 的 **MPS** GPU 加速）、`numpy`、`datasets`。

**验证：** 按要求把"测试驱动代码"拆到独立文件 `train_demo.py`，用一个玩具"复制序列"任务（模型需要原样输出输入的数字）验证整条链路：3000 步训练后 loss 从 ~2.6 降到 0.33，5/5 测试样例全部输出正确 —— 证明 Encoder / Decoder / 注意力 / 掩码全部接线正确。

## 2. 接真实数据：中译英翻译

**数据集：** [Helsinki-NLP/opus-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100)（en-zh 子集）。

**`data.py`** —— 数据处理模块：
- 中文分词：按字符切分（不引入额外分词库）
- 英文分词：小写化 + 正则拆词/标点
- `Vocab`：只用训练集词频建表，特殊符号 `<pad>/<bos>/<eos>/<unk>` 固定为 id 0-3
- `TranslationDataset` + `collate_fn`：转 id、按 batch 动态 padding

**`train_translation.py`** —— 基线模型训练驱动，**`translate.py`** —— 对应推理脚本（支持命令行单句 / 交互模式）。

### 基线模型结果

| 项目 | 数值 |
|---|---|
| 训练数据 | 20,000 句下载 → 过滤后 13,223 句训练 / 493 句验证 |
| 词表 | 中文 2,743 / 英文 4,819 |
| 模型 | d_model=128，4 头，3 层，d_ff=256 |
| 参数量 | 2,593,619（约 259 万） |
| 训练 | 12 epoch，train_loss 5.72 → 3.42，val_loss 5.00 → 4.01 |
| Checkpoint | `checkpoint_2.6M.pt`，约 10 MB（3 个 embedding/输出层就占了 61% 的参数） |

**翻译样例（偏弱）：**
```
你今天吃饭了吗？   -> you have a little <unk> ?
联合国海地特派团    -> united nations united nations
谢谢你            -> thank you .
```

还画了一张 [训练 Loss 曲线的可视化图表](https://claude.ai/code/artifact/ad371058-804e-4d29-9d3a-7bcc96222734)，可以悬浮查看每个 epoch 的具体数值。

## 3. 放大规模实验：数据 ×10，模型维度先 10x 后改 5x

**新数据：** 200,000 句训练 / 2,000 句验证（OPUS-100 en-zh 验证集全部只有 2000 句，到顶了）→ 过滤后 127,063 句训练 / 989 句验证。词表涨到中文 5,169 / 英文 12,000。

### 第一次尝试：d_model ×10（1280 维）

- 参数量 1.36 亿，实测在 MPS 上一个 epoch要 ~10 分钟，12 个 epoch 要 ~2 小时，超出单次前台命令能等待的时长
- 跑了 1 个 epoch（`checkpoint_136M.pt`）：train_loss 3.97 / val_loss 3.72，用时 581.8s，之后按你的要求改小了规模

### 后续把 136M 模型练到 4 个 epoch（新建 `train_translation_136m.py` 专门续训）

觉得只训 1 轮太少，用专门的续训脚本（同样是跑一个 epoch 存档退出的设计）把 `checkpoint_136M.pt` 接着训到了 4 个 epoch：

| epoch | train_loss | val_loss | 耗时 |
|---|---|---|---|
| 1 | 3.9733 | 3.7246 | 581.8s |
| 2 | 3.1183 | 3.5462 | 596.8s |
| 3 | 2.6551 | 3.5414 | 608.7s |
| 4 | 2.2336 | 3.6100 | 591.4s |

val_loss 走势和 43M 模型几乎一样：第 2、3 轮走平（3.55→3.54），第 4 轮回升（3.61）——**136M 参数并没有比 43M 更扛过拟合**，说明瓶颈已经不在模型容量，而在 12.7 万句对的数据量。对应推理脚本 `translate_136m.py` 实测下来，136M 模型在个别句子上（"你今天吃饭了吗？"、"这个问题很复杂"）翻得甚至不如参数量小 3 倍的 43M 模型，进一步印证了"继续加参数量边际收益已经转负"。

### 改成 d_model ×5（640 维）—— 实际完整跑完的版本

**`train_translation_large.py`**（脚本设计成跑一个 epoch 就自动存档退出，重复调用即可续训，避免挂后台），对应推理脚本 **`translate_large.py`**。

| epoch | train_loss | val_loss | 耗时 |
|---|---|---|---|
| 1 | 4.0966 | 3.7891 | 191.8s |
| 2 | 3.1790 | 3.5319 | 219.7s |
| 3 | 2.6352 | 3.5361 | 218.8s |
| 4 | 2.1676 | 3.6779 | 215.1s |

- 模型：d_model=640，8 头，3 层，d_ff=1280，**参数量 43,361,120**（约 4336 万）
- Checkpoint：`checkpoint_43M.pt`
- **观察到过拟合**：第 2 轮起 val_loss 不再下降甚至回升（3.53→3.54→3.68），但 train_loss 一路下跌（3.18→2.17）—— 12.7 万句对喂给 4330 万参数的模型，继续加 epoch 大概率是在背训练集，不是真的变强

### 效果对比：基线 vs 5倍模型

| 中文 | 基线（259万参数）| 5倍模型（4330万参数）|
|---|---|---|
| 你今天吃饭了吗？ | you have a little `<unk>` ? | you're eating dinner today ? |
| 联合国海地特派团 | united nations united nations | **united nations mission in haiti**（和参考答案一字不差）|
| 谢谢你 | thank you . | thank you . |
| 我爱你 | i love you . | i love you . |
| 这个问题很复杂 | （未测）| this is a very complicated question . |

数据量和模型容量放大后，翻译的语序和结构明显更合理，`<unk>` 也少了。

## 4. 超大模型尝试：d_model ×25（0.7B，中止未完成）

在 5倍模型基础上想再放大 5 倍（d_model 640→3200，等于原始 128 的 25 倍）。实测：

- 参数量 **708,021,600（约 0.71B）**——已经和 GPT-2 XL（1.5B）同一个量级
- batch size 对速度影响巨大（内存压力导致的悬崖式下降）：batch=64 时慢到 **17.6 小时/epoch**，batch=32 是 74.5 分钟，实测最优的 batch=24 也要 **约 63 分钟/epoch**
- 权重+梯度+Adam 动量方差预计占用约 10.5GB（这台 Mac 是 M5 Pro，24GB 统一内存）
- 只打算跑 1 个 epoch 看看效果，但训练过程中电脑明显变卡，你叫停了任务（`TaskStop`），**没有产出 checkpoint**，进程已确认清理干净

对应脚本 `train_translation_xlarge.py` 保留在项目里，如果之后想在系统更空闲、或者调小一点规模（比如 d_model=1600，约 12.5 倍）的情况下再试，可以直接用。

## 5. 三个模型的完整超参数配置

| 配置项 | checkpoint_2.6M.pt | checkpoint_43M.pt | checkpoint_136M.pt |
|---|---|---|---|
| 参数量 | 2,593,619 | 43,361,120 | 135,862,240 |
| d_model | 128 | 640 | 1280 |
| num_heads | 4 | 8 | 8 |
| num_layers | 3 | 3 | 3 |
| d_ff | 256 | 1280 | 2560 |
| dropout | 0.1 | 0.1 | 0.1 |
| max_len | 40 | 40 | 40 |
| batch_size | 64 | 128 | 64（第1轮）→ 128（第2-4轮）|
| learning rate | 3e-4 (Adam) | 3e-4 (Adam) | 3e-4 (Adam) |
| 已训练 epoch | 12 | 4 | 4 |
| 训练数据 | 20k 原始 → 13,223 条过滤后 | 200k 原始 → 127,063 条过滤后 | 同 checkpoint_43M.pt |
| 验证数据 | 1k 原始 → 493 条过滤后 | 2k 原始 → 989 条过滤后 | 同 checkpoint_43M.pt |
| 中文词表 | 2,743 | 5,169 | 5,169 |
| 英文词表 | 4,819 | 12,000 | 12,000 |
| 文件大小 | 10 MB | 496 MB | 1.5 GB |

> 文件比"参数量×4字节"算出来的纯权重大小要大好几倍，是因为 Adam 优化器把每个参数的一阶矩、二阶矩也一起存进了 checkpoint（相当于多存 2 份同等大小的数据）；真要部署的话只需要导出纯权重，通常还会再做量化压缩。

`checkpoint_136M.pt` 现在有专门的独立脚本 `train_translation_136m.py` / `translate_136m.py`，不再和 43M 那套（`train_translation_large.py` / `translate_large.py`）共用同一个脚本，避免以后改维度参数时互相覆盖搞混。

## 6. 产出文件一览

| 文件 | 说明 |
|---|---|
| `simple_transformer.py` | Transformer 模型定义（详细中文注释） |
| `train_demo.py` | 玩具任务训练驱动，验证模型代码本身正确 |
| `data.py` | 分词 / 词表 / Dataset 定义 |
| `train_translation.py` | 基线中译英训练驱动 → `checkpoint_2.6M.pt` |
| `translate.py` | 基线模型推理脚本 |
| `train_translation_large.py` | 43M 模型训练驱动（可续训）→ `checkpoint_43M.pt` |
| `translate_large.py` | 43M 模型推理脚本 |
| `train_translation_136m.py` | 136M 模型训练驱动（可续训）→ `checkpoint_136M.pt` |
| `translate_136m.py` | 136M 模型推理脚本 |
| `train_translation_xlarge.py` | 0.7B 超大模型训练驱动（中止，未产出 checkpoint） |
| `data_raw_train.jsonl` / `data_raw_val.jsonl` | 2万/1千句原始数据（基线用） |
| `data_raw_train_big.jsonl` / `data_raw_val_big.jsonl` | 20万/2千句原始数据（放大实验用） |
| `checkpoint_2.6M.pt` / `checkpoint_43M.pt` / `checkpoint_136M.pt` | 三次训练的权重存档（都已训练到可比较的 epoch 数）|

## 7. 三个模型翻译效果最终对比

| 中文 | 基线（259万）| 43M | 136M |
|---|---|---|---|
| 你今天吃饭了吗？ | you have a little `<unk>` ? | you're eating dinner today ? | are you getting this ? |
| 联合国海地特派团 | united nations united nations | **united nations mission in haiti** | **united nations mission in haiti** |
| 谢谢你 | thank you . | thank you . | thank you . |
| 我爱你 | i love you . | i love you . | i love you . |
| 这个问题很复杂 | （未测）| this is a very complicated question . | it ' s a very complicated . |

43M → 136M 参数量涨了 3 倍，但翻译效果没有同步变好，个别句子甚至更差——**瓶颈已经从"模型容量不够"转移到"数据量不够"**，同样 12.7 万句对喂给更大的模型只是更快过拟合。

## 8. 如果继续往下做

- **43M 和 136M 都在第 2~3 轮后 val_loss 走平/回升** —— 继续加参数量或 epoch 边际收益已经很低，更值得做的是加数据量、加 dropout，或者按 val_loss 做 early stopping
- 现在中文是字符级、英文是单词级分词，遇到生僻词容易变 `<unk>` —— 换成 BPE/subword 分词（比如接 `sentencepiece`）能明显缓解
- 0.7B 那次因为电脑变卡被中止——想再试的话建议挑系统空闲的时段，或者先降到 d_model=1600（约 12.5 倍）这种中间规模
