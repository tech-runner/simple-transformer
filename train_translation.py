"""
测试驱动文件：用真实的中译英语料训练 Transformer。

数据：Helsinki-NLP/opus-100 的 en-zh 子集（已下载到本地）
    data_raw_train.jsonl —— 2 万句训练数据
    data_raw_val.jsonl   —— 1000 句验证数据

模型：simple_transformer.py 里手搓的 Transformer（编码器输入中文，
解码器生成英文），数据处理用 data.py 里的分词 / 词表 / Dataset。

运行方式：
    source .venv/bin/activate
    python train_translation.py

训练完会做两件事：
    1) 打印训练集/验证集的 loss 曲线，确认模型确实在学习
    2) 挑几条验证集句子跑一遍推理，把"中文输入 / 模型翻译 / 参考答案"
       打印出来，直观感受当前这个小模型的翻译水平
    3) 把模型权重和词表存到 checkpoint.pt，方便之后直接加载来用，不用重新训练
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

TRAIN_PATH = "data_raw_train.jsonl"
VAL_PATH = "data_raw_val.jsonl"
CKPT_PATH = "checkpoint_2.6M.pt"
MAX_LEN = 30  # 句子太长的样本在 data.py 里已经被过滤掉了，这里要跟那边保持一致


def build_data(device, batch_size: int = 64):
    print("读取并分词训练/验证数据 ...")
    train_pairs = load_pairs(TRAIN_PATH, max_len=MAX_LEN)
    val_pairs = load_pairs(VAL_PATH, max_len=MAX_LEN)
    print(f"训练样本: {len(train_pairs)} 条，验证样本: {len(val_pairs)} 条")

    # 词表只能用训练集的词频来建，验证集不能参与建词表（避免信息泄漏）
    src_vocab = Vocab([zh for zh, _ in train_pairs], min_freq=2, max_size=6000)   # 中文字符表
    tgt_vocab = Vocab([en for _, en in train_pairs], min_freq=2, max_size=8000)   # 英文单词表
    print(f"中文词表大小: {len(src_vocab)}，英文词表大小: {len(tgt_vocab)}")

    train_ds = TranslationDataset(train_pairs, src_vocab, tgt_vocab)
    val_ds = TranslationDataset(val_pairs, src_vocab, tgt_vocab)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    return train_loader, val_loader, src_vocab, tgt_vocab, val_pairs


def evaluate(model, val_loader, criterion, device):
    """在验证集上算平均 loss（不更新参数），用来判断有没有过拟合。"""
    model.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for src, tgt in val_loader:
            src, tgt = src.to(device), tgt.to(device)
            tgt_input, tgt_label = tgt[:, :-1], tgt[:, 1:]
            logits = model(src, tgt_input)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_label.reshape(-1))
            # 按有效 token 数（去掉 pad）加权平均，这样不同长度的 batch 之间才可比
            n_tokens = (tgt_label != PAD).sum().item()
            total_loss += loss.item() * n_tokens
            total_tokens += n_tokens
    return total_loss / max(total_tokens, 1)


@torch.no_grad()
def translate_examples(model, val_pairs, src_vocab, tgt_vocab, device, n: int = 8):
    """挑几条验证集句子，让模型自回归生成英文翻译，打印出来直观看效果。"""
    model.eval()
    print("\n===== 翻译效果抽样（中文输入 / 模型翻译 / 参考答案）=====")
    for zh_tokens, en_tokens in val_pairs[:n]:
        src_ids = torch.tensor([src_vocab.encode(zh_tokens)], dtype=torch.long, device=device)
        pred_ids = model.greedy_decode(src_ids, bos_idx=BOS, eos_idx=EOS, max_len=MAX_LEN + 5)
        pred_tokens = tgt_vocab.decode(pred_ids[0].tolist())

        print(f"中文  : {''.join(zh_tokens)}")
        print(f"模型  : {' '.join(pred_tokens)}")
        print(f"参考  : {' '.join(en_tokens)}")
        print("-" * 50)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    print(f"设备: {device}")

    train_loader, val_loader, src_vocab, tgt_vocab, val_pairs = build_data(device)

    model = Transformer(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        d_model=128,
        num_heads=4,
        num_layers=3,
        d_ff=256,
        max_len=MAX_LEN + 10,
        dropout=0.1,
        pad_idx=PAD,
    ).to(device)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD)

    num_epochs = 12
    for epoch in range(1, num_epochs + 1):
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
        print(f"epoch {epoch:2d} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} | {elapsed:.1f}s")

    translate_examples(model, val_pairs, src_vocab, tgt_vocab, device)

    # 把模型权重和词表一起存起来，下次可以直接加载，不用重新训练
    torch.save(
        {
            "model_state": model.state_dict(),
            "src_itos": src_vocab.itos,
            "tgt_itos": tgt_vocab.itos,
        },
        CKPT_PATH,
    )
    print(f"\n模型已保存到 {CKPT_PATH}")


if __name__ == "__main__":
    main()
