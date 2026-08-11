"""
推理脚本：加载 train_translation_large.py 训练好的 checkpoint_5x.pt。

架构参数必须和训练时（train_translation_large.py 里的 D_MODEL / NUM_HEADS /
D_FF / NUM_LAYERS）完全一致，否则 load_state_dict 会报形状不匹配。

用法同 translate.py：
    python translate_large.py "一句中文"
    python translate_large.py   # 交互模式
"""

import sys

import torch

from simple_transformer import Transformer
from data import PAD, BOS, EOS, Vocab, tokenize_zh

CKPT_PATH = "checkpoint_43M.pt"
MAX_LEN = 30
D_MODEL = 640
NUM_HEADS = 8
D_FF = D_MODEL * 2
NUM_LAYERS = 3


def load_model(device):
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    src_vocab = Vocab.from_itos(ckpt["src_itos"])
    tgt_vocab = Vocab.from_itos(ckpt["tgt_itos"])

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
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, src_vocab, tgt_vocab, ckpt.get("epoch")


@torch.no_grad()
def translate(text: str, model, src_vocab, tgt_vocab, device) -> str:
    zh_tokens = tokenize_zh(text)
    src_ids = torch.tensor([src_vocab.encode(zh_tokens)], dtype=torch.long, device=device)
    pred_ids = model.greedy_decode(src_ids, bos_idx=BOS, eos_idx=EOS, max_len=MAX_LEN + 5)
    pred_tokens = tgt_vocab.decode(pred_ids[0].tolist())
    return " ".join(pred_tokens)


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("加载模型 ...")
    model, src_vocab, tgt_vocab, epoch = load_model(device)
    print(f"加载完成（设备: {device}，训练了 {epoch} 个 epoch，中文词表 {len(src_vocab)}，英文词表 {len(tgt_vocab)}）\n")

    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        print(f"中文: {text}")
        print(f"英文: {translate(text, model, src_vocab, tgt_vocab, device)}")
        return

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
