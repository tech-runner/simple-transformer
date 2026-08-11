"""
中译英数据处理模块：分词 + 词表 + Dataset。

数据来自 Helsinki-NLP/opus-100 的 en-zh 语料（已经下载到本地的
data_raw_train.jsonl / data_raw_val.jsonl，每行一个 JSON：
    {"translation": {"en": "...", "zh": "..."}}

分词策略（为了不引入额外的分词库，故意选了最简单可靠的方式）：
    - 中文：按字符切分，比如 "你好世界" -> ['你','好','世','界']
      （中文没有空格分词天然边界，字符级切分虽然粒度细，
        但简单、鲁棒、不用装 jieba 这类分词库）
    - 英文：小写化后用正则把单词和标点分开，
      比如 "Hello, world!" -> ['hello', ',', 'world', '!']

这个文件只包含"定义"（分词函数、词表类、Dataset 类），
真正跑训练的驱动代码在 train_translation.py 里。
"""

import json
import re
from collections import Counter

import torch
from torch.utils.data import Dataset

# ------------------------------------------------------------
# 特殊符号，src（中文）和 tgt（英文）两个词表统一用这套 id，
# 这样 Transformer 的 pad_idx 才能对两边通用
# ------------------------------------------------------------
PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]


def tokenize_en(text: str):
    """英文分词：小写化 + 用正则把"连续字母数字"和"单个标点"分开。"""
    text = text.lower()
    return re.findall(r"[a-z0-9]+|[^\sa-z0-9]", text)


def tokenize_zh(text: str):
    """中文分词：按字符切分（不做分词，直接把每个字当一个 token）。"""
    return list(text.strip())


class Vocab:
    """
    最简单的词表：token <-> id 的双向映射。

    只用训练集统计词频来建词表（验证集/测试集不能"偷看"），
    出现次数太少的词会被砍掉、统一映射成 <unk>，
    这样可以把词表大小控制在合理范围，避免 Embedding 层参数爆炸。
    """

    def __init__(self, token_lists, min_freq: int = 2, max_size: int = 10000):
        counter = Counter()
        for tokens in token_lists:
            counter.update(tokens)

        # 特殊符号永远排在最前面，id 固定为 0,1,2,3
        self.itos = list(SPECIAL_TOKENS)
        # 按词频从高到低排序，只保留词频 >= min_freq 的词，最多 max_size 个
        for token, freq in counter.most_common():
            if freq < min_freq:
                break
            if len(self.itos) >= max_size:
                break
            self.itos.append(token)

        self.stoi = {token: idx for idx, token in enumerate(self.itos)}

    @classmethod
    def from_itos(cls, itos):
        """用推理时从 checkpoint 里读出来的 itos 列表直接重建词表，不用重新统计词频。"""
        vocab = cls.__new__(cls)
        vocab.itos = list(itos)
        vocab.stoi = {token: idx for idx, token in enumerate(vocab.itos)}
        return vocab

    def __len__(self):
        return len(self.itos)

    def encode(self, tokens):
        """token 列表 -> id 列表，词表里没有的词一律映射成 <unk>。"""
        unk_id = self.stoi["<unk>"]
        return [self.stoi.get(t, unk_id) for t in tokens]

    def decode(self, ids):
        """id 列表 -> token 列表，遇到 <pad>/<bos>/<eos> 就停止或跳过。"""
        tokens = []
        for i in ids:
            token = self.itos[i]
            if token == "<eos>":
                break
            if token in ("<pad>", "<bos>"):
                continue
            tokens.append(token)
        return tokens


def load_pairs(jsonl_path: str, max_len: int = 30):
    """
    读取 jsonl 文件，做分词，并过滤掉太长或者是空句子的样本。

    过长的句子会让 batch 里的 padding 变多、训练变慢，
    所以只保留中英文分词后长度都 <= max_len 的句子对。
    返回：[(zh_tokens, en_tokens), ...]
    """
    pairs = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)["translation"]
            zh, en = obj["zh"].strip(), obj["en"].strip()
            if not zh or not en:
                continue
            zh_tokens = tokenize_zh(zh)
            en_tokens = tokenize_en(en)
            if len(zh_tokens) == 0 or len(zh_tokens) > max_len:
                continue
            if len(en_tokens) == 0 or len(en_tokens) > max_len:
                continue
            pairs.append((zh_tokens, en_tokens))
    return pairs


class TranslationDataset(Dataset):
    """把 (中文 token 列表, 英文 token 列表) 转成 (中文 id 序列, 英文 id 序列)。"""

    def __init__(self, pairs, src_vocab: Vocab, tgt_vocab: Vocab):
        self.pairs = pairs
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        zh_tokens, en_tokens = self.pairs[idx]
        src_ids = self.src_vocab.encode(zh_tokens)
        # 目标序列训练时用 teacher forcing，需要手动加上 <bos> / <eos>
        tgt_ids = [BOS] + self.tgt_vocab.encode(en_tokens) + [EOS]
        return torch.tensor(src_ids, dtype=torch.long), torch.tensor(tgt_ids, dtype=torch.long)


def collate_fn(batch):
    """
    DataLoader 每次取出一个 batch 后调用：把长短不一的句子补齐（padding）成矩阵。

    batch 里的每个样本长度都不同，没法直接堆成一个 tensor，
    所以要先找出这个 batch 里最长的句子，其余句子在后面补 <pad>（id=0）补到一样长。
    """
    src_batch, tgt_batch = zip(*batch)

    src_max_len = max(len(s) for s in src_batch)
    tgt_max_len = max(len(t) for t in tgt_batch)

    src_padded = torch.full((len(src_batch), src_max_len), PAD, dtype=torch.long)
    tgt_padded = torch.full((len(tgt_batch), tgt_max_len), PAD, dtype=torch.long)

    for i, (s, t) in enumerate(zip(src_batch, tgt_batch)):
        src_padded[i, : len(s)] = s
        tgt_padded[i, : len(t)] = t

    return src_padded, tgt_padded
