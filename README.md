# Hand-Built Transformer: From Scratch to a Chinese-English Translator

A from-scratch PyTorch implementation of the Transformer architecture (as in *Attention Is All You Need*), built to learn the mechanics end to end — then scaled up through several sizes on a real Chinese→English translation task to see how model size and data size actually trade off in practice.

## Setup

Checkpoints (up to 1.5GB) and the raw downloaded datasets are gitignored — they're easy to regenerate and don't belong in git history. To reproduce from scratch:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch numpy datasets
```

Download the data (baseline: 20K/1K pairs; scaling experiments: 200K/2K pairs):

```python
from datasets import load_dataset

# baseline
load_dataset("Helsinki-NLP/opus-100", "en-zh", split="train[:20000]").to_json("data_raw_train.jsonl")
load_dataset("Helsinki-NLP/opus-100", "en-zh", split="validation[:1000]").to_json("data_raw_val.jsonl")

# scaling experiments (10x)
load_dataset("Helsinki-NLP/opus-100", "en-zh", split="train[:200000]").to_json("data_raw_train_big.jsonl")
load_dataset("Helsinki-NLP/opus-100", "en-zh", split="validation").to_json("data_raw_val_big.jsonl")
```

Then run any of the `train_*.py` scripts (e.g. `python train_translation.py`) to train, and the matching `translate_*.py` script to run inference against the resulting checkpoint.

## 1. Building the Transformer from scratch

**Goal:** a minimal Transformer that actually runs, with every module clearly commented for learning purposes.

**[`simple_transformer.py`](simple_transformer.py)** — implemented module by module, following the original paper:

| Module | Purpose |
|---|---|
| `PositionalEncoding` | sin/cos positional encoding so the model knows token order |
| `MultiHeadAttention` | scaled dot-product attention + multi-head concatenation |
| `PositionwiseFeedForward` | the two-layer per-position feed-forward network |
| `EncoderLayer` / `DecoderLayer` | self-attention / masked self-attention + cross-attention + FFN, each wrapped in residual connections + LayerNorm |
| `Encoder` / `Decoder` | token embedding + positional encoding + N stacked layers |
| `make_padding_mask` / `make_causal_mask` | mask out PAD tokens; stop the decoder from "peeking" at future tokens |
| `Transformer` | wires encoder + decoder together, includes `greedy_decode` for autoregressive inference |

**Environment:** a local `.venv` with `torch` (2.8.0, with Apple Silicon **MPS** GPU acceleration), `numpy`, and `datasets`.

**Sanity check:** the training driver was deliberately kept in a separate file, [`train_demo.py`](train_demo.py), from the model definition. It trains the model on a toy "copy the sequence" task (echo the input digits back out) to verify the whole pipeline end to end: after 3,000 steps, loss dropped from ~2.6 to 0.33, and all 5 test sequences were reproduced perfectly — confirming the encoder, decoder, attention, and masking were all wired correctly before touching real data.

## 2. Real data: Chinese → English translation

**Dataset:** [Helsinki-NLP/opus-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100) (en-zh subset).

**[`data.py`](data.py)** — data pipeline:
- Chinese tokenization: character-level (no extra segmentation library needed)
- English tokenization: lowercased + regex split into words/punctuation
- `Vocab`: built only from training-set frequencies; `<pad>/<bos>/<eos>/<unk>` are fixed as ids 0–3
- `TranslationDataset` + `collate_fn`: converts to ids and pads dynamically per batch

[`train_translation.py`](train_translation.py) trains the baseline model; [`translate.py`](translate.py) is the matching inference script (single-sentence CLI or interactive REPL).

### Baseline model

| | |
|---|---|
| Training data | 20,000 sentence pairs downloaded → 13,223 after length filtering (13,223 train / 493 val) |
| Vocab | Chinese 2,743 / English 4,819 |
| Architecture | d_model=128, 4 heads, 3 layers, d_ff=256 |
| Parameters | 2,593,619 (~2.6M) |
| Training | 12 epochs, train_loss 5.72 → 3.42, val_loss 5.00 → 4.01 |
| Checkpoint | `checkpoint_2.6M.pt`, ~10 MB (the embedding + output-projection layers alone account for 61% of all parameters) |

**Sample translations (weak, as expected of a 2.6M-parameter model):**
```
你今天吃饭了吗？   -> you have a little <unk> ?
联合国海地特派团    -> united nations united nations
谢谢你            -> thank you .
```

A [loss-curve chart](https://claude.ai/code/artifact/ad371058-804e-4d29-9d3a-7bcc96222734) visualizes train/val loss across all 12 epochs, with hover tooltips per epoch.

## 3. Scaling up: 10x data, then two model-size experiments

**New data:** 200,000 sentence pairs downloaded for training (OPUS-100's en-zh validation split only has 2,000 pairs total, so that's the ceiling there) → filtered to 127,063 train / 989 validation pairs. Vocab grew to Chinese 5,169 / English 12,000.

### 43M-parameter model (d_model=640, 5x the baseline)

[`train_translation_large.py`](train_translation_large.py) trains this model — designed to save a checkpoint and exit after every single epoch, so it can be safely re-invoked to resume rather than requiring one long background run. [`translate_large.py`](translate_large.py) is the matching inference script.

| epoch | train_loss | val_loss | time |
|---|---|---|---|
| 1 | 4.0966 | 3.7891 | 191.8s |
| 2 | 3.1790 | 3.5319 | 219.7s |
| 3 | 2.6352 | 3.5361 | 218.8s |
| 4 | 2.1676 | 3.6779 | 215.1s |

- Architecture: d_model=640, 8 heads, 3 layers, d_ff=1280, **43,361,120 parameters** (~43M)
- Checkpoint: `checkpoint_43M.pt`
- **Overfitting observed:** starting epoch 2, val_loss stops improving and eventually rises (3.53 → 3.54 → 3.68) while train_loss keeps dropping (3.18 → 2.17) — with only 127K training pairs, a 43M-parameter model is well past the point of diminishing returns from more epochs; it's memorizing, not generalizing.

### 136M-parameter model (d_model=1280, 10x the baseline)

First run: only 1 epoch (`checkpoint_136M.pt`, train_loss 3.97 / val_loss 3.72, 581.8s) — at ~10 minutes/epoch, a full 12-epoch run would have taken ~2 hours, well past what a single foreground command could wait for, so training was paused there initially.

Later continued to 4 total epochs using a dedicated resumable script, [`train_translation_136m.py`](train_translation_136m.py) (kept separate from the 43M script to avoid ever mixing up the two architectures) and [`translate_136m.py`](translate_136m.py) for inference:

| epoch | train_loss | val_loss | time |
|---|---|---|---|
| 1 | 3.9733 | 3.7246 | 581.8s |
| 2 | 3.1183 | 3.5462 | 596.8s |
| 3 | 2.6551 | 3.5414 | 608.7s |
| 4 | 2.2336 | 3.6100 | 591.4s |

val_loss follows almost the same curve as the 43M model — flattening at epochs 2–3 (3.55 → 3.54), then rising at epoch 4 (3.61). **The extra 3x parameters over the 43M model didn't buy any extra resistance to overfitting.** On a handful of test sentences, the 136M model was occasionally *worse* than the smaller 43M model (see the comparison table below) — a sign the bottleneck had shifted from model capacity to training-data volume.

### Baseline vs. 43M translation comparison

| Chinese | Baseline (2.6M params) | 43M model |
|---|---|---|
| 你今天吃饭了吗？ | you have a little `<unk>` ? | you're eating dinner today ? |
| 联合国海地特派团 | united nations united nations | **united nations mission in haiti** (exact match to reference) |
| 谢谢你 | thank you . | thank you . |
| 我爱你 | i love you . | i love you . |
| 这个问题很复杂 | (not tested) | this is a very complicated question . |

Scaling up data and model capacity together produced noticeably better word order and sentence structure, with far fewer `<unk>` tokens.

## 4. Pushing further: a 0.7B-parameter attempt (aborted)

Tried scaling the 43M model up another 5x (d_model 640 → 3200, i.e. 25x the original baseline). Measured on-device before committing to a full run:

- **708,021,600 parameters (~0.71B)** — already in the same ballpark as GPT-2 XL (1.5B)
- Batch size had an outsized effect on speed, with a sharp memory-pressure cliff: batch=64 collapsed to **17.6 hours/epoch**, batch=32 took 74.5 minutes, and the best setting found, batch=24, still needed **~63 minutes/epoch**
- Weights + gradients + Adam's first/second moment estimates were projected to use ~10.5GB (on a 24GB-unified-memory Apple M5 Pro)
- The plan was a single exploratory epoch, but the machine became noticeably sluggish during training, so the run was stopped (`TaskStop`) before completion — **no checkpoint was produced**, and the process was confirmed fully cleaned up.

The training script, [`train_translation_xlarge.py`](train_translation_xlarge.py), is kept in the repo for a future attempt when the machine is idle, or at a more moderate scale (e.g. d_model=1600, ~12.5x baseline).

## 5. Full hyperparameter reference

| | checkpoint_2.6M.pt | checkpoint_43M.pt | checkpoint_136M.pt |
|---|---|---|---|
| Parameters | 2,593,619 | 43,361,120 | 135,862,240 |
| d_model | 128 | 640 | 1280 |
| num_heads | 4 | 8 | 8 |
| num_layers | 3 | 3 | 3 |
| d_ff | 256 | 1280 | 2560 |
| dropout | 0.1 | 0.1 | 0.1 |
| max_len | 40 | 40 | 40 |
| batch_size | 64 | 128 | 64 (epoch 1) → 128 (epochs 2-4) |
| learning rate | 3e-4 (Adam) | 3e-4 (Adam) | 3e-4 (Adam) |
| epochs trained | 12 | 4 | 4 |
| training data | 20K raw → 13,223 filtered | 200K raw → 127,063 filtered | same as checkpoint_43M.pt |
| validation data | 1K raw → 493 filtered | 2K raw → 989 filtered | same as checkpoint_43M.pt |
| Chinese vocab | 2,743 | 5,169 | 5,169 |
| English vocab | 4,819 | 12,000 | 12,000 |
| file size | 10 MB | 496 MB | 1.5 GB |

> Checkpoint files are several times larger than "parameter count × 4 bytes" would suggest, because the Adam optimizer's per-parameter first and second moment estimates are saved alongside the weights (effectively two extra copies of the same size). A deployment export would only need the raw weights — typically quantized down further from there.

## 6. Final three-way translation comparison

| Chinese | Baseline (2.6M) | 43M | 136M |
|---|---|---|---|
| 你今天吃饭了吗？ | you have a little `<unk>` ? | you're eating dinner today ? | are you getting this ? |
| 联合国海地特派团 | united nations united nations | **united nations mission in haiti** | **united nations mission in haiti** |
| 谢谢你 | thank you . | thank you . | thank you . |
| 我爱你 | i love you . | i love you . | i love you . |
| 这个问题很复杂 | (not tested) | this is a very complicated question . | it ' s a very complicated . |

Tripling parameters from 43M to 136M did not translate into better output — on a couple of sentences it was slightly worse. **The bottleneck has clearly shifted from "not enough model capacity" to "not enough training data."** Feeding the same 127K sentence pairs to a bigger model just means faster memorization, not better generalization.

## Repository layout

| File | Description |
|---|---|
| `simple_transformer.py` | Transformer model definitions (heavily commented) |
| `train_demo.py` | Toy-task training driver, validates the model code itself |
| `data.py` | Tokenization / vocabulary / Dataset definitions |
| `train_translation.py` | Baseline training driver → `checkpoint_2.6M.pt` |
| `translate.py` | Baseline inference script |
| `train_translation_large.py` | 43M model training driver (resumable) → `checkpoint_43M.pt` |
| `translate_large.py` | 43M model inference script |
| `train_translation_136m.py` | 136M model training driver (resumable) → `checkpoint_136M.pt` |
| `translate_136m.py` | 136M model inference script |
| `train_translation_xlarge.py` | 0.7B-parameter training driver (aborted run, no checkpoint produced) |
| `data_raw_train.jsonl` / `data_raw_val.jsonl` | 20K/1K raw sentence pairs (baseline) |
| `data_raw_train_big.jsonl` / `data_raw_val_big.jsonl` | 200K/2K raw sentence pairs (scaling experiments) |
| `session_summary.md` | The original write-up in Chinese |

## Next steps

- val_loss plateaus/rises after epoch 2–3 for both the 43M and 136M models — more epochs or more parameters have low (or negative) marginal returns at this point; more training data, stronger dropout, or early stopping on val_loss would matter more
- Chinese tokenization is character-level and English is word-level, so rare words easily become `<unk>` — switching to BPE/subword tokenization (e.g. via `sentencepiece`) would likely help noticeably
- The 0.7B attempt was stopped because of system load — worth retrying when the machine is idle, or at a more moderate scale (e.g. d_model=1600, ~12.5x baseline)
