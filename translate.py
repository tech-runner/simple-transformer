"""
推理脚本：加载 train_translation.py 训练好的 checkpoint.pt，做中译英翻译。

用法 1（交互模式，一句句输入中文，回车就翻译，空行或 Ctrl+D 退出）：
    source .venv/bin/activate
    python translate.py

用法 2（命令行直接给一句话）：
    python translate.py "你今天吃饭了吗？"
"""

import sys

import torch

from simple_transformer import Transformer
from data import PAD, BOS, EOS, Vocab, tokenize_zh

CKPT_PATH = "checkpoint_2.6M.pt"
MAX_LEN = 30  # 必须和 train_translation.py 里训练时用的 MAX_LEN 保持一致


def load_model(device):
    # weights_only=False：这个 checkpoint 里除了权重还存了词表(list[str])，不是纯 tensor
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    src_vocab = Vocab.from_itos(ckpt["src_itos"])
    tgt_vocab = Vocab.from_itos(ckpt["tgt_itos"])

    # 模型结构要和训练时完全一致，否则 load_state_dict 会报形状不匹配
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
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, src_vocab, tgt_vocab


@torch.no_grad()
def translate(text: str, model, src_vocab, tgt_vocab, device) -> str:
    zh_tokens = tokenize_zh(text)
    src_ids = torch.tensor([src_vocab.encode(zh_tokens)], dtype=torch.long, device=device)
    pred_ids = model.greedy_decode(src_ids, bos_idx=BOS, eos_idx=EOS, max_len=MAX_LEN + 5)
    pred_tokens = tgt_vocab.decode(pred_ids[0].tolist())
    return " ".join(pred_tokens)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("加载模型 ...")
    model, src_vocab, tgt_vocab = load_model(device)
    print(f"加载完成（设备: {device}，中文词表 {len(src_vocab)}，英文词表 {len(tgt_vocab)}）\n")

    # 命令行模式：python translate.py "一句中文"
    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        print(f"中文: {text}")
        print(f"英文: {translate(text, model, src_vocab, tgt_vocab, device)}")
        return

    # 交互模式：一直读用户输入直到空行 / Ctrl+D
    print("输入中文句子回车翻译，输入空行或按 Ctrl+D 退出。")
    while True:
        try:
            text = input("中文> ").strip()
        except EOFError:
            break
        if not text:
            break
        print("英文>", translate(text, model, src_vocab, tgt_vocab, device))


if __name__ == "__main__":
    main()
