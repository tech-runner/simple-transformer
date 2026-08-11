"""
最简单的 Transformer 手搓实现（PyTorch）。

结构完全对照论文《Attention Is All You Need》：
    Embedding + 位置编码
    -> Encoder（N 层：自注意力 + 前馈网络）
    -> Decoder（N 层：掩码自注意力 + 编码器-解码器注意力 + 前馈网络）
    -> 输出层（线性 + softmax，预测下一个词的概率）

为了能在几秒内跑完并且看得懂，模型维度故意设得很小
（d_model=32, 2 层, 4 个注意力头），逻辑和真实的 Transformer 完全一样，
只是把"大"换成了"小"。

这个文件只包含模型本身（Encoder / Decoder / Attention 等模块的定义）。
测试驱动（训练 + 推理的 demo）在另一个文件 train_demo.py 里，
运行方式：
    source .venv/bin/activate
    python train_demo.py
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. 位置编码 (Positional Encoding)
# ------------------------------------------------------------
# Self-Attention 本身不知道 token 的先后顺序（它对所有位置一视同仁），
# 所以需要额外告诉模型"这是第几个词"。
# 论文用固定的 sin/cos 函数生成一组和词向量等长的编码，直接加到词向量上。
# 这里的编码不参与训练（不是 nn.Parameter），用 register_buffer 存起来。
# ============================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        # pe[pos, i] 是第 pos 个位置、第 i 个维度上的编码值
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)
        # div_term 用于控制不同维度上 sin/cos 的频率，偶数维用 sin，奇数维用 cos
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)，方便直接广播到 batch 维
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        seq_len = x.size(1)
        # 把对应长度的位置编码切出来，直接加到词向量上
        return x + self.pe[:, :seq_len, :]


# ============================================================
# 2. 多头注意力 (Multi-Head Attention)
# ------------------------------------------------------------
# 核心公式：Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
# 直觉：拿 Q（我想找什么）去和所有 K（每个位置能提供什么）做相似度打分，
# 打分经过 softmax 变成权重，再用这个权重对 V（每个位置的实际内容）做加权求和。
#
# "多头"指的是把 d_model 切成 num_heads 份，每一份独立做一次上面的注意力，
# 这样模型可以同时从多个不同的"角度/子空间"去关注序列中的信息，
# 最后把所有头的结果拼接起来，再过一个线性层融合。
# ============================================================
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"
        self.d_k = d_model // num_heads   # 每个头的维度
        self.num_heads = num_heads

        # Q、K、V 各自的线性映射，以及最后融合多头结果的输出映射
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        # query/key/value: (batch, seq_len, d_model)
        # mask: (batch, 1, seq_len_q, seq_len_k)，True/1 表示"可以看"，False/0 表示"要屏蔽"
        batch_size = query.size(0)

        # 1) 线性映射后，把 d_model 拆成 (num_heads, d_k)，
        #    并把 head 维度换到 batch 后面，方便对每个头并行做矩阵乘法
        #    (batch, seq_len, d_model) -> (batch, num_heads, seq_len, d_k)
        Q = self.w_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # 2) 缩放点积注意力：QK^T / sqrt(d_k)
        #    scores: (batch, num_heads, seq_len_q, seq_len_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            # 把被屏蔽的位置的分数设成负无穷，softmax 之后权重就趋近于 0
            scores = scores.masked_fill(mask == 0, float("-1e9"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 3) 用注意力权重对 V 加权求和
        out = torch.matmul(attn_weights, V)  # (batch, num_heads, seq_len_q, d_k)

        # 4) 把多个头的结果拼接回 d_model，再过输出线性层融合
        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)
        return self.w_o(out)


# ============================================================
# 3. 前馈网络 (Position-wise Feed-Forward Network)
# ------------------------------------------------------------
# 对序列中每个位置独立地做同一个"升维再降维"的变换：
#   Linear(d_model -> d_ff) -> ReLU -> Linear(d_ff -> d_model)
# 注意力负责"在不同位置之间交换信息"，FFN 负责"在单个位置内部做非线性加工"，
# 两者配合是 Transformer 的基本套路。
# ============================================================
class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ============================================================
# 4. 编码器层 (Encoder Layer)
# ------------------------------------------------------------
# 每层 = 自注意力子层 + 前馈子层，每个子层都用"残差连接 + LayerNorm"包起来：
#   x = LayerNorm(x + Sublayer(x))
# 残差连接让梯度更容易往回传（不会因为堆很多层而消失），
# LayerNorm 让每一层的输出分布保持稳定，训练更容易收敛。
# ============================================================
class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        # 子层 1：自注意力——序列中每个位置去看整个源序列（自己也能看自己）
        attn_out = self.self_attn(x, x, x, src_mask)
        x = self.norm1(x + self.dropout(attn_out))

        # 子层 2：前馈网络
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x


# ============================================================
# 5. 解码器层 (Decoder Layer)
# ------------------------------------------------------------
# 比编码器层多一个"编码器-解码器注意力"子层，一共三个子层：
#   1) 掩码自注意力：只能看"当前位置及之前"的目标序列，不能看未来
#      （否则训练时模型会"偷看"到还没生成的答案）
#   2) 编码器-解码器注意力：Q 来自解码器，K/V 来自编码器的输出，
#      让解码器在生成每个词时能参考源序列的信息
#   3) 前馈网络
# ============================================================
class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, src_mask, tgt_mask):
        # memory 是编码器的最终输出，代表整个源序列的语义表示

        # 子层 1：掩码自注意力（tgt_mask 里包含了"不能看未来"的下三角掩码）
        attn_out = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_out))

        # 子层 2：编码器-解码器注意力，Q 来自解码器自身，K/V 来自编码器输出
        cross_out = self.cross_attn(x, memory, memory, src_mask)
        x = self.norm2(x + self.dropout(cross_out))

        # 子层 3：前馈网络
        ffn_out = self.ffn(x)
        x = self.norm3(x + self.dropout(ffn_out))
        return x


# ============================================================
# 6. 编码器 (Encoder) = 词嵌入 + 位置编码 + N 层 EncoderLayer
# ============================================================
class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, num_layers, d_ff, max_len, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.d_model = d_model
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_mask):
        # src: (batch, src_len) —— token id 序列
        # 词嵌入按惯例乘 sqrt(d_model)，让嵌入的数值尺度和位置编码相当（论文做法）
        x = self.embedding(src) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        x = self.dropout(x)
        for layer in self.layers:
            x = layer(x, src_mask)
        return x  # (batch, src_len, d_model)，即 memory，供解码器做交叉注意力用


# ============================================================
# 7. 解码器 (Decoder) = 词嵌入 + 位置编码 + N 层 DecoderLayer + 输出层
# ============================================================
class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, num_layers, d_ff, max_len, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.d_model = d_model
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout)
        # 最后把 d_model 维的向量投影回词表大小，得到每个词的打分（logits）
        self.output_proj = nn.Linear(d_model, vocab_size)

    def forward(self, tgt, memory, src_mask, tgt_mask):
        # tgt: (batch, tgt_len)
        x = self.embedding(tgt) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        x = self.dropout(x)
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.output_proj(x)  # (batch, tgt_len, vocab_size) —— 未归一化的 logits


# ============================================================
# 8. 掩码工具函数 (Masks)
# ------------------------------------------------------------
# - padding mask：批次里的句子长短不一，短句子会用 PAD 补齐，
#   这些补位不应该参与注意力计算，所以要遮住。
# - causal mask（下三角掩码）：解码器在预测第 t 个词时，
#   只能看到第 1..t 个词，看不到 t+1 之后的"未来"，否则就是作弊。
# ============================================================
def make_padding_mask(seq: torch.Tensor, pad_idx: int) -> torch.Tensor:
    # seq: (batch, seq_len) -> mask: (batch, 1, 1, seq_len)
    # 后面两个 1 是为了广播到 (num_heads, seq_len_q) 维度
    return (seq != pad_idx).unsqueeze(1).unsqueeze(2)


def make_causal_mask(seq_len: int, device) -> torch.Tensor:
    # 下三角矩阵：第 i 行第 j 列为 1 表示"位置 i 可以看到位置 j"（j <= i）
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device)).bool()
    return mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, seq_len)


# ============================================================
# 9. 完整 Transformer = Encoder + Decoder
# ============================================================
class Transformer(nn.Module):
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 32,
        num_heads: int = 4,
        num_layers: int = 2,
        d_ff: int = 64,
        max_len: int = 100,
        dropout: float = 0.1,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.pad_idx = pad_idx
        self.encoder = Encoder(src_vocab_size, d_model, num_heads, num_layers, d_ff, max_len, dropout)
        self.decoder = Decoder(tgt_vocab_size, d_model, num_heads, num_layers, d_ff, max_len, dropout)

    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        # src: (batch, src_len)，tgt: (batch, tgt_len)（训练时用 teacher forcing 整段喂进去）
        src_mask = make_padding_mask(src, self.pad_idx)

        tgt_pad_mask = make_padding_mask(tgt, self.pad_idx)
        tgt_causal_mask = make_causal_mask(tgt.size(1), tgt.device)
        # 目标序列既要遮住 PAD，也要遮住"未来"，两个条件同时满足才能看
        tgt_mask = tgt_pad_mask & tgt_causal_mask

        memory = self.encoder(src, src_mask)                     # 编码源序列
        logits = self.decoder(tgt, memory, src_mask, tgt_mask)   # 解码生成目标序列
        return logits  # (batch, tgt_len, tgt_vocab_size)

    @torch.no_grad()
    def greedy_decode(self, src: torch.Tensor, bos_idx: int, eos_idx: int, max_len: int = 20):
        """推理时没有现成的目标序列，只能一个词一个词地自回归生成。"""
        self.eval()
        device = src.device
        src_mask = make_padding_mask(src, self.pad_idx)
        memory = self.encoder(src, src_mask)

        batch_size = src.size(0)
        ys = torch.full((batch_size, 1), bos_idx, dtype=torch.long, device=device)  # 从 BOS 开始

        for _ in range(max_len - 1):
            tgt_mask = make_causal_mask(ys.size(1), device)  # 生成阶段没有 PAD，只需要因果掩码
            out = self.decoder(ys, memory, src_mask, tgt_mask)
            next_token = out[:, -1, :].argmax(dim=-1, keepdim=True)  # 取最后一步概率最大的词
            ys = torch.cat([ys, next_token], dim=1)
            if (next_token == eos_idx).all():
                break
        return ys
