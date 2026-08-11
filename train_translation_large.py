"""
测试驱动文件：更大规模的中译英训练（数据 10 倍、d_model 10 倍）。

和 train_translation.py 的区别只有"规模"：
    数据：20,000 句 -> 200,000 句（过滤后约 12.7 万句参与训练）
    d_model：128 -> 1280（对应地把 num_heads、d_ff 也按比例放大，
              保持"头的宽度"和"FFN/d_model 的比例"和原来一致）
    参数量：259 万 -> 1.36 亿

这个规模在 CPU/MPS 上一个 epoch 就要 9~10 分钟，没法像小模型那样一次性
跑完还实时看到每个 epoch 的打印。所以这个脚本设计成"跑一个 epoch 就存档退出"：
每次运行都会自动从上次的 checkpoint 继续训练一个 epoch，
这样可以分成好几次调用，每次都能看到当次 epoch 的 train_loss / val_loss，
不需要挂后台一次性跑几十分钟。

运行方式（重复跑这一条命令 N 次，就是训练 N 个 epoch）：
    source .venv/bin/activate
    python train_translation_large.py
"""

import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from simple_transformer import Transformer
from data import (
    PAD, BOS, EOS,
    Vocab, TranslationDataset, collate_fn, load_pairs,
)

TRAIN_PATH = "data_raw_train_big.jsonl"
VAL_PATH = "data_raw_val_big.jsonl"
CKPT_PATH = "checkpoint_43M.pt"
MAX_LEN = 30
BATCH_SIZE = 128

# ---- 放大 5 倍的模型维度（数据量还是 10 倍不变）----
D_MODEL = 640        # 原来 128 的 5 倍
NUM_HEADS = 8        # 640 能被 8 整除，头宽度 640/8=80
D_FF = D_MODEL * 2   # 和原模型保持一样的比例（原来 d_ff = 2 * d_model = 256）
NUM_LAYERS = 3        # 层数不属于"model dimension"，保持不变


def build_data():
    print("读取并分词训练/验证数据（较大规模，第一次会慢几秒）...")
    train_pairs = load_pairs(TRAIN_PATH, max_len=MAX_LEN)
    val_pairs = load_pairs(VAL_PATH, max_len=MAX_LEN)
    print(f"训练样本: {len(train_pairs)} 条，验证样本: {len(val_pairs)} 条")

    src_vocab = Vocab([zh for zh, _ in train_pairs], min_freq=2, max_size=8000)
    tgt_vocab = Vocab([en for _, en in train_pairs], min_freq=2, max_size=12000)
    print(f"中文词表大小: {len(src_vocab)}，英文词表大小: {len(tgt_vocab)}")

    train_ds = TranslationDataset(train_pairs, src_vocab, tgt_vocab)
    val_ds = TranslationDataset(val_pairs, src_vocab, tgt_vocab)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    return train_loader, val_loader, src_vocab, tgt_vocab, val_pairs


def evaluate(model, val_loader, criterion, device):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for src, tgt in val_loader:
            src, tgt = src.to(device), tgt.to(device)
            tgt_input, tgt_label = tgt[:, :-1], tgt[:, 1:]
            logits = model(src, tgt_input)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_label.reshape(-1))
            n_tokens = (tgt_label != PAD).sum().item()
            total_loss += loss.item() * n_tokens
            total_tokens += n_tokens
    return total_loss / max(total_tokens, 1)


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(0)

    train_loader, val_loader, src_vocab, tgt_vocab, _ = build_data()

    model = Transformer(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        d_ff=D_FF,
        max_len=MAX_LEN + 10,
        dropout=0.1,
        pad_idx=PAD,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD)

    start_epoch = 0
    try:
        ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt["epoch"]
        print(f"从 checkpoint 恢复：已经训练了 {start_epoch} 个 epoch，本次继续训练第 {start_epoch + 1} 个 epoch")
    except FileNotFoundError:
        print(f"没有找到 {CKPT_PATH}，从头开始训练第 1 个 epoch")
        print(f"设备: {device}，模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # ---- 只训练"这一次调用"对应的 1 个 epoch，跑完立刻存档退出 ----
    model.train()
    start = time.time()
    total_loss, total_tokens = 0.0, 0

    for src, tgt in train_loader:
        src, tgt = src.to(device), tgt.to(device)
        tgt_input, tgt_label = tgt[:, :-1], tgt[:, 1:]

        logits = model(src, tgt_input)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_label.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        n_tokens = (tgt_label != PAD).sum().item()
        total_loss += loss.item() * n_tokens
        total_tokens += n_tokens

    train_loss = total_loss / max(total_tokens, 1)
    val_loss = evaluate(model, val_loader, criterion, device)
    elapsed = time.time() - start

    epoch = start_epoch + 1
    print(f"epoch {epoch:2d} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} | {elapsed:.1f}s")

    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epoch,
            "src_itos": src_vocab.itos,
            "tgt_itos": tgt_vocab.itos,
        },
        CKPT_PATH,
    )
    print(f"已保存到 {CKPT_PATH}（累计训练 {epoch} 个 epoch）")


if __name__ == "__main__":
    main()
