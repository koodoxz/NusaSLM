"""REQ-SLM-007: Pure-Python GGUF v3 exporter compatible with llama.cpp."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np
import torch

from nusaslm.model.transformer import NusaTransformer
from nusaslm.tokenizer.bpe import NusaTokenizer, SPECIAL_TOKENS

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

# GGUF Metadata Value Types
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

# GGML Tensor Types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1


def _pack_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv(key: str, vtype: int, val: Any) -> bytes:
    out = bytearray(_pack_string(key))
    out.extend(struct.pack("<I", vtype))
    if vtype == GGUF_TYPE_UINT32:
        out.extend(struct.pack("<I", int(val)))
    elif vtype == GGUF_TYPE_FLOAT32:
        out.extend(struct.pack("<f", float(val)))
    elif vtype == GGUF_TYPE_STRING:
        out.extend(_pack_string(str(val)))
    elif vtype == GGUF_TYPE_ARRAY:
        elem_type, items = val
        out.extend(struct.pack("<IQ", elem_type, len(items)))
        for it in items:
            if elem_type == GGUF_TYPE_STRING:
                out.extend(_pack_string(str(it)))
            elif elem_type == GGUF_TYPE_UINT32:
                out.extend(struct.pack("<I", int(it)))
            elif elem_type == GGUF_TYPE_INT32:
                out.extend(struct.pack("<i", int(it)))
            else:
                raise ValueError(f"Unsupported array elem_type: {elem_type}")
    else:
        raise ValueError(f"Unsupported GGUF value type: {vtype}")
    return bytes(out)


def _extract_tokenizer_vocab(tokenizer: NusaTokenizer) -> Tuple[List[str], List[int], List[str]]:
    raw = json.loads(tokenizer._tok.to_str())
    vocab: Dict[str, int] = raw["model"]["vocab"]
    inv = [None] * len(vocab)
    for tok_str, idx in vocab.items():
        inv[idx] = tok_str
    tokens = [t if t is not None else "" for t in inv]
    special_set = set(SPECIAL_TOKENS)
    token_types = [3 if t in special_set else 1 for t in tokens]
    merges_raw = raw["model"].get("merges", [])
    merges = [" ".join(m) if isinstance(m, list) else str(m) for m in merges_raw]
    return tokens, token_types, merges


def _collect_tensors(model: NusaTransformer, dtype: str) -> List[Tuple[str, np.ndarray, int]]:
    sd = model.state_dict()
    pairs: List[Tuple[str, torch.Tensor]] = [
        ("token_embd.weight", sd["tok_embeddings.weight"]),
        ("output_norm.weight", sd["norm.weight"]),
        ("output.weight", sd.get("output.weight", sd["tok_embeddings.weight"])),
    ]
    for i in range(model.cfg.n_layers):
        p = f"layers.{i}"
        pairs.extend(
            [
                (f"blk.{i}.attn_norm.weight", sd[f"{p}.attn_norm.weight"]),
                (f"blk.{i}.attn_q.weight", sd[f"{p}.attn.wq.weight"]),
                (f"blk.{i}.attn_k.weight", sd[f"{p}.attn.wk.weight"]),
                (f"blk.{i}.attn_v.weight", sd[f"{p}.attn.wv.weight"]),
                (f"blk.{i}.attn_output.weight", sd[f"{p}.attn.wo.weight"]),
                (f"blk.{i}.ffn_norm.weight", sd[f"{p}.ffn_norm.weight"]),
                (f"blk.{i}.ffn_gate.weight", sd[f"{p}.ffn.w_gate.weight"]),
                (f"blk.{i}.ffn_up.weight", sd[f"{p}.ffn.w_up.weight"]),
                (f"blk.{i}.ffn_down.weight", sd[f"{p}.ffn.w_down.weight"]),
            ]
        )

    out: List[Tuple[str, np.ndarray, int]] = []
    for name, tensor in pairs:
        t_cpu = tensor.detach().cpu()
        if t_cpu.ndim == 1 or dtype == "f32":
            arr = t_cpu.to(torch.float32).numpy()
            gtype = GGML_TYPE_F32
        else:
            arr = t_cpu.to(torch.float16).numpy()
            gtype = GGML_TYPE_F16
        out.append((name, np.ascontiguousarray(arr), gtype))
    return out


def export_to_gguf(
    model: NusaTransformer,
    tokenizer: NusaTokenizer,
    out_path: Union[str, Path],
    dtype: str = "f16",
) -> Path:
    """Write a complete GGUF v3 file readable by llama.cpp."""
    if dtype not in ("f16", "f32"):
        raise ValueError("dtype must be 'f16' or 'f32'")

    cfg = model.cfg
    tokens, token_types, merges = _extract_tokenizer_vocab(tokenizer)
    tensors = _collect_tensors(model, dtype)

    kvs: List[Tuple[str, int, Any]] = [
        ("general.architecture", GGUF_TYPE_STRING, "llama"),
        ("general.name", GGUF_TYPE_STRING, cfg.model_name),
        ("llama.context_length", GGUF_TYPE_UINT32, cfg.context_length),
        ("llama.embedding_length", GGUF_TYPE_UINT32, cfg.d_model),
        ("llama.block_count", GGUF_TYPE_UINT32, cfg.n_layers),
        ("llama.feed_forward_length", GGUF_TYPE_UINT32, cfg.d_ff),
        ("llama.attention.head_count", GGUF_TYPE_UINT32, cfg.n_heads),
        ("llama.attention.head_count_kv", GGUF_TYPE_UINT32, cfg.n_kv_heads),
        ("llama.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, cfg.norm_eps),
        ("llama.rope.dimension_count", GGUF_TYPE_UINT32, cfg.head_dim),
        ("llama.rope.freq_base", GGUF_TYPE_FLOAT32, cfg.rope_theta),
        ("tokenizer.ggml.model", GGUF_TYPE_STRING, "gpt2"),
        ("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, tokens)),
        ("tokenizer.ggml.token_type", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, token_types)),
        ("tokenizer.ggml.merges", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, merges)),
        ("tokenizer.ggml.bos_token_id", GGUF_TYPE_UINT32, tokenizer.bos_id),
        ("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, tokenizer.eos_id),
        ("tokenizer.ggml.padding_token_id", GGUF_TYPE_UINT32, tokenizer.pad_id),
    ]

    header_buf = bytearray()
    header_buf.extend(GGUF_MAGIC)
    header_buf.extend(struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs)))
    for k, vt, v in kvs:
        header_buf.extend(_pack_kv(k, vt, v))

    offset = 0
    for name, arr, gtype in tensors:
        header_buf.extend(_pack_string(name))
        # GGML stores shape in reverse (ne[0] = cols, ne[1] = rows)
        ggml_dims = list(reversed(arr.shape))
        header_buf.extend(struct.pack("<I", len(ggml_dims)))
        for d in ggml_dims:
            header_buf.extend(struct.pack("<Q", d))
        header_buf.extend(struct.pack("<IQ", gtype, offset))
        nbytes = arr.nbytes
        pad = (GGUF_ALIGNMENT - (nbytes % GGUF_ALIGNMENT)) % GGUF_ALIGNMENT
        offset += nbytes + pad

    pad_hdr = (GGUF_ALIGNMENT - (len(header_buf) % GGUF_ALIGNMENT)) % GGUF_ALIGNMENT
    header_buf.extend(b"\x00" * pad_hdr)

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("wb") as f:
        f.write(header_buf)
        for _, arr, _ in tensors:
            raw_bytes = arr.tobytes()
            f.write(raw_bytes)
            pad = (GGUF_ALIGNMENT - (len(raw_bytes) % GGUF_ALIGNMENT)) % GGUF_ALIGNMENT
            if pad:
                f.write(b"\x00" * pad)
    return dst


def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def _read_val(f, vtype: int) -> Any:
    if vtype == GGUF_TYPE_UINT32:
        return struct.unpack("<I", f.read(4))[0]
    if vtype == GGUF_TYPE_INT32:
        return struct.unpack("<i", f.read(4))[0]
    if vtype == GGUF_TYPE_FLOAT32:
        return struct.unpack("<f", f.read(4))[0]
    if vtype == GGUF_TYPE_STRING:
        return _read_str(f)
    if vtype == GGUF_TYPE_ARRAY:
        etype, count = struct.unpack("<IQ", f.read(12))
        return [_read_val(f, etype) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF vtype: {vtype}")


def read_gguf_header(path: Union[str, Path]) -> Dict[str, Any]:
    """Parse GGUF v3 header, metadata KV pairs, and tensor names for verification."""
    with Path(path).open("rb") as f:
        magic = f.read(4)
        version, tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
        metadata: Dict[str, Any] = {}
        for _ in range(kv_count):
            k = _read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            metadata[k] = _read_val(f, vt)
        tensor_names: List[str] = []
        for _ in range(tensor_count):
            tname = _read_str(f)
            ndims = struct.unpack("<I", f.read(4))[0]
            f.read(8 * ndims + 12)
            tensor_names.append(tname)
    return {
        "magic": magic,
        "version": version,
        "tensor_count": tensor_count,
        "metadata": metadata,
        "tensor_names": tensor_names,
    }
