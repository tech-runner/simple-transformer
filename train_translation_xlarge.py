"""
测试驱动文件：超大规模的中译英训练（5倍模型的再 5 倍 = d_model 25 倍，数据还是 10 倍）。

和 train_translation_large.py 的区别只有"规模"：
    d_model：640（5倍模型）-> 3200（再放大5倍，是原始 128 的 25 倍）
    参数量：4330万 -> 7.08 亿

实测这个规模在 24GB 统一内存的 MPS 上：
    - batch=64 时会因为内存压力慢到 ~17.6 小时/epoch（不能用）
    - batch=24 是实测最快的档位，约 63 分钟/epoch

7 亿参数配只有 12.7 万句训练数据，参数/数据比例严重失衡，很容易过拟合，
所以这次只打算跑 1 个 epoch，纯粹看看"这么大的模型跑起来是什么样子"，
不追求收敛。脚本设计和 train_translation_large.py 一样：跑一个 epoch 就
存档退出，如果之后想继续训练，重复运行这个文件就会从 checkpoint 接着跑。

运行方式：
    source .venv/bin/activate
    python train_translation_xlarge.py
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
CKPT_PATH = "checkpoint_25x.pt"
MAX_LEN = 30
BATCH_SIZE = 24  # 实测这个规模下内存压力最小、速度最快的 batch size

# ---- 放大 25 倍的模型维度（5倍模型的再 5 倍，数据量还是 10 倍不变）----
D_MODEL = 3200        # 640 的 5 倍，也就是原始 128 的 25 倍
NUM_HEADS = 8          # 3200 能被 8 整除，头宽度 3200/8=400
D_FF = D_MODEL * 2     # 和原模型保持一样的比例（原来 d_ff = 2 * d_model = 256）
NUM_LAYERS = 3          # 层数不属于"model dimension"，保持不变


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
