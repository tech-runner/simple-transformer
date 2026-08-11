"""
测试驱动文件：训练 + 推理 demo。

模型定义在 simple_transformer.py 里，这个文件只负责"驱动"模型：
造数据 -> 训练 -> 推理，用来验证 simple_transformer.py 里的
Encoder / Decoder / Attention / Mask 这些模块接得对不对、跑不跑得通。

任务定义：用一个"复制序列"任务——输入一串随机数字，比如 [3,7,5,2]，
模型要原样输出 [3,7,5,2]。这个任务足够简单，几千步内就能训练收敛，
很适合用来验证 Transformer 的整体流程是否正确。

词表设计：
    0 = PAD（占位）, 1 = BOS（句子开始）, 2 = EOS（句子结束）
    3~12 分别对应数字 0~9

运行方式：
    source .venv/bin/activate
    python train_demo.py
"""

import torch
import torch.nn as nn

from simple_transformer import Transformer

PAD, BOS, EOS = 0, 1, 2
VOCAB_SIZE = 13  # 3 个特殊符号 + 10 个数字


def make_batch(batch_size: int, seq_len: int, device):
    """随机生成一批"复制任务"的训练数据。"""
    # 源序列：纯数字（映射到 token id 3~12）
    src = torch.randint(3, VOCAB_SIZE, (batch_size, seq_len), device=device)

    # 目标序列（teacher forcing 用）：BOS + 数字 + EOS
    bos_col = torch.full((batch_size, 1), BOS, device=device)
    eos_col = torch.full((batch_size, 1), EOS, device=device)
    tgt = torch.cat([bos_col, src, eos_col], dim=1)

    # 解码器的输入是 tgt 去掉最后一个词，标签是 tgt 去掉第一个词（错开一位）
    # 例如 tgt = [BOS,3,7,5,EOS]
    #   decoder 输入 = [BOS,3,7,5]    -> 用来预测
    #   标签       = [3,7,5,EOS]     -> 期望预测出的下一个词
    tgt_input = tgt[:, :-1]
    tgt_label = tgt[:, 1:]
    return src, tgt_input, tgt_label


def train_demo():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    model = Transformer(
        src_vocab_size=VOCAB_SIZE,
        tgt_vocab_size=VOCAB_SIZE,
        d_model=32,
        num_heads=4,
        num_layers=2,
        d_ff=64,
        max_len=20,
        dropout=0.1,
        pad_idx=PAD,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    # PAD 不参与 loss 计算（ignore_index）
    criterion = nn.CrossEntropyLoss(ignore_index=PAD)

    print(f"设备: {device}，模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    print("开始训练『复制序列』任务 ...")

    model.train()
    for step in range(1, 3001):
        src, tgt_input, tgt_label = make_batch(batch_size=32, seq_len=6, device=device)

        logits = model(src, tgt_input)  # (batch, tgt_len, vocab)
        # CrossEntropyLoss 要求把 (batch, tgt_len, vocab) 展平成 (batch*tgt_len, vocab)
        loss = criterion(logits.reshape(-1, VOCAB_SIZE), tgt_label.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 200 == 0:
            print(f"step {step:4d} | loss {loss.item():.4f}")

    # ---- 训练完之后，实际做一次推理，看模型是否真的学会了"原样复制" ----
    print("\n训练结束，做几个推理例子看看效果：")
    model.eval()
    test_src, _, _ = make_batch(batch_size=5, seq_len=6, device=device)
    pred = model.greedy_decode(test_src, bos_idx=BOS, eos_idx=EOS, max_len=8)

    def to_digits(tokens):
        # 把 token id 转回数字，去掉特殊符号，方便阅读
        return [t - 3 for t in tokens.tolist() if t not in (PAD, BOS, EOS)]

    for i in range(test_src.size(0)):
        src_digits = to_digits(test_src[i])
        pred_digits = to_digits(pred[i])
        ok = "✔" if src_digits == pred_digits else "✘"
        print(f"输入: {src_digits}  ->  模型输出: {pred_digits}  {ok}")


if __name__ == "__main__":
    train_demo()
