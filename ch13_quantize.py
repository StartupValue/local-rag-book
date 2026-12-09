"""第 13 章: 量子化で重みがどれだけ小さくなり、どれだけずれるかを確かめる。

(1) Qwen3 8B 4bit のファイルから、元のパラメータ数と、16 ビットで持った場合の大きさを計算する。
(2) 埋め込みモデル Ruri v3（float32 で配布）の重み行列 1 枚を 8・4・3・2 ビットに量子化し、大きさと誤差を測る。
"""
import os
from pathlib import Path

import mlx.core as mx
import numpy as np
from safetensors import safe_open

from huggingface_hub import snapshot_download

# 手元にダウンロード済みのフォルダを使うときは MODEL_DIR・EMB_DIR で上書きする
LLM_DIR = Path(os.environ.get("MODEL_DIR") or snapshot_download("mlx-community/Qwen3-8B-4bit"))
EMB_DIR = Path(os.environ.get("EMB_DIR") or snapshot_download("cl-nagoya/ruri-v3-310m"))
GB = 1024**3

# --- (1) パラメータ数 ---
params = 0
stored_bytes = 0
for file in sorted(LLM_DIR.glob("*.safetensors")):
    with safe_open(file, "np") as f:
        names = list(f.keys())
        for name in names:
            t = f.get_slice(name)
            shape = t.get_shape()
            dtype = t.get_dtype()
            count = int(np.prod(shape))
            stored_bytes += count * {"U32": 4, "BF16": 2, "F16": 2, "F32": 4}[dtype]
            if name.endswith((".scales", ".biases")):
                continue  # 量子化の補助情報（元のパラメータではない）
            if dtype == "U32":
                count *= 8  # 4 ビットの値を 32 ビット整数 1 個に 8 個詰めている
            params += count
print(f"パラメータ数: {params / 1e9:.2f} B（{params:,} 個）")
print(f"ファイルに保存されている大きさ: {stored_bytes / GB:.2f} GB")
print(f"16 ビット（bf16）で持った場合: {params * 2 / GB:.2f} GB")
print(f"32 ビット（float32）で持った場合: {params * 4 / GB:.2f} GB")

# --- (2) 重み行列 1 枚を量子化してみる ---
with safe_open(EMB_DIR / "model.safetensors", "np") as f:
    name = next(n for n in f.keys() if n.endswith("mlp.Wo.weight"))
    weight = f.get_tensor(name)
print(f"\n対象: Ruri v3 の {name}、形 {weight.shape}、{weight.dtype}")
w = mx.array(weight)
original = weight.astype(np.float32)
print(f"{'形式':<10}{'大きさ':>10}{'元との比':>8}{'平均の相対誤差':>14}")
print(f"{'float32':<10}{w.nbytes / 1024**2:>8.2f}MB{1.0:>9.2f}{'-':>14}")
w16 = w.astype(mx.bfloat16)
err16 = np.abs(np.array(w16.astype(mx.float32)) - original).mean() / np.abs(original).mean()
print(f"{'bf16':<10}{w16.nbytes / 1024**2:>8.2f}MB{w16.nbytes / w.nbytes:>9.2f}{err16:>14.6f}")
for bits in (8, 4, 3, 2):
    packed, scales, biases = mx.quantize(w, group_size=64, bits=bits)
    restored = np.array(mx.dequantize(packed, scales, biases, group_size=64, bits=bits))
    size = packed.nbytes + scales.nbytes + biases.nbytes
    err = np.abs(restored - original).mean() / np.abs(original).mean()
    print(f"{str(bits) + 'bit':<10}{size / 1024**2:>8.2f}MB{size / w.nbytes:>9.2f}{err:>14.6f}")

# 4bit で 1 つのグループ（64 個）がどう表されるかを覗く
packed, scales, biases = mx.quantize(w, group_size=64, bits=4)
first = original[0, :8]
restored = np.array(mx.dequantize(packed, scales, biases, group_size=64, bits=4))[0, :8]
print("\n先頭の 8 個（元の値 → 4bit から戻した値）")
for a, b in zip(first, restored):
    print(f"  {a:+.5f} → {b:+.5f}")
print(f"このグループの scale = {scales[0, 0].item():.6f}, bias = {biases[0, 0].item():+.6f}")
