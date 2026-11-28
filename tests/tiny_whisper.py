"""A very small made-up Whisper model for tests: the same parts and names as the real Hinglish model, random
numbers inside, a few kilobytes of word list. It hears nothing sensible; it proves the download, the conversion and
the speech engine fit together."""
import json
import struct
from pathlib import Path

import numpy as np

D, ENC, DEC, HEADS, MELS, VOCAB = 80, 2, 4, 20, 128, 51866
SPECIAL_FROM = 50257


def _tokenizer(path: Path):
    """Whisper's numbering: ordinary words, then the special marks from 50257 on (time marks are added by the converter)."""
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
    letters = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {t: i for i, t in enumerate(letters)}
    for i in range(len(vocab), SPECIAL_FROM):
        vocab[f"w{i}"] = i
    tk = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    langs = ["en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it", "id", "hi"]
    langs += [f"q{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(100 - len(langs))]
    marks = (["<|endoftext|>", "<|startoftranscript|>"] + [f"<|{x}|>" for x in langs]
             + ["<|translate|>", "<|transcribe|>", "<|startoflm|>", "<|startofprev|>", "<|nospeech|>", "<|notimestamps|>"]
             + ["<|%.2f|>" % (i * 0.02) for i in range(1501)])
    tk.add_special_tokens([AddedToken(m, special=True, normalized=False) for m in marks])
    assert tk.get_vocab_size() == VOCAB, tk.get_vocab_size()
    tk.save(str(path))


def weights(seed=1) -> dict:
    """{name: array} named as Transformers names them. The output layer shares the word embeddings, so isn't stored."""
    rng = np.random.default_rng(seed)
    out = {}

    def add(name, *shape):
        out["model." + name] = (rng.standard_normal(shape) * 0.25).astype(np.float32)

    def block(at, parts):
        for p in parts:
            for x in "qkv":
                add(f"{at}.{p}.{x}_proj.weight", D, D)
                if x != "k":
                    add(f"{at}.{p}.{x}_proj.bias", D)
            add(f"{at}.{p}.out_proj.weight", D, D)
            add(f"{at}.{p}.out_proj.bias", D)
            add(f"{at}.{p}_layer_norm.weight", D)
            add(f"{at}.{p}_layer_norm.bias", D)
        for name, a, b in (("fc1", 2 * D, D), ("fc2", D, 2 * D)):
            add(f"{at}.{name}.weight", a, b)
            add(f"{at}.{name}.bias", a)
        add(f"{at}.final_layer_norm.weight", D)
        add(f"{at}.final_layer_norm.bias", D)

    add("encoder.conv1.weight", D, MELS, 3)
    add("encoder.conv1.bias", D)
    add("encoder.conv2.weight", D, D, 3)
    add("encoder.conv2.bias", D)
    add("encoder.embed_positions.weight", 1500, D)
    for i in range(ENC):
        block(f"encoder.layers.{i}", ["self_attn"])
    add("decoder.embed_tokens.weight", VOCAB, D)
    add("decoder.embed_positions.weight", 448, D)
    for i in range(DEC):
        block(f"decoder.layers.{i}", ["self_attn", "encoder_attn"])
    for side in ("encoder", "decoder"):
        add(f"{side}.layer_norm.weight", D)
        add(f"{side}.layer_norm.bias", D)
    return out


def _safetensors(path: Path, tensors: dict):
    """Written by hand, with the three number formats a published model may use."""
    header, blobs, at = {}, [], 0
    for i, (name, a) in enumerate(tensors.items()):
        kind = ("F32", "F16", "BF16")[i % 3]
        if kind == "F32":
            raw = a.astype("<f4").tobytes()
        elif kind == "F16":
            raw = a.astype("<f2").tobytes()
        else:
            raw = (a.astype("<f4").view("<u4") >> 16).astype("<u2").tobytes()
        header[name] = {"dtype": kind, "shape": list(a.shape), "data_offsets": [at, at + len(raw)]}
        blobs.append(raw)
        at += len(raw)
    head = json.dumps({"__metadata__": {"format": "pt"}, **header}).encode()
    path.write_bytes(struct.pack("<Q", len(head)) + head + b"".join(blobs))


def make(folder) -> Path:
    """The files a model page holds, in `folder`."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps({
        "model_type": "whisper", "d_model": D, "encoder_layers": ENC, "decoder_layers": DEC,
        "encoder_attention_heads": HEADS, "decoder_attention_heads": HEADS, "encoder_ffn_dim": 2 * D,
        "decoder_ffn_dim": 2 * D, "num_mel_bins": MELS, "vocab_size": VOCAB}), encoding="utf-8")
    _tokenizer(folder / "tokenizer.json")
    _safetensors(folder / "model.safetensors", weights())
    return folder


# ---- Whisper's own formulas in plain numpy, as the model's makers' library (Transformers) computes them: what the
# converted model is checked against, so a part put in the wrong place shows up
def _linear(w, at, x):
    out = x @ w[f"model.{at}.weight"].T
    bias = w.get(f"model.{at}.bias")
    return out if bias is None else out + bias


def _norm(w, at, x):
    mean = x.mean(-1, keepdims=True)
    var = ((x - mean) ** 2).mean(-1, keepdims=True)
    return (x - mean) / np.sqrt(var + 1e-5) * w[f"model.{at}.weight"] + w[f"model.{at}.bias"]


def _gelu(x):
    from math import sqrt
    # erf to within 1.5e-7 (Abramowitz and Stegun 7.1.26)
    z = x / sqrt(2)
    t = 1 / (1 + 0.3275911 * np.abs(z))
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf = np.sign(z) * (1 - poly * np.exp(-z * z))
    return 0.5 * x * (1 + erf)


def _attend(w, at, x, other, causal=False):
    split = lambda a: a.reshape(a.shape[0], HEADS, D // HEADS).transpose(1, 0, 2)   # noqa: E731
    q, k, v = split(_linear(w, at + ".q_proj", x)), split(_linear(w, at + ".k_proj", other)), split(_linear(w, at + ".v_proj", other))
    s = q @ k.transpose(0, 2, 1) / np.sqrt(D // HEADS)
    if causal:
        s = np.where(np.triu(np.ones(s.shape[-2:]), 1) > 0, -1e30, s)
    s = np.exp(s - s.max(-1, keepdims=True))
    s /= s.sum(-1, keepdims=True)
    return _linear(w, at + ".out_proj", (s @ v).transpose(1, 0, 2).reshape(x.shape[0], D))


def _block(w, at, x, encoded=None):
    h = _norm(w, at + ".self_attn_layer_norm", x)
    x = x + _attend(w, at + ".self_attn", h, h, causal=encoded is not None)
    if encoded is not None:
        x = x + _attend(w, at + ".encoder_attn", _norm(w, at + ".encoder_attn_layer_norm", x), encoded)
    h = _gelu(_linear(w, at + ".fc1", _norm(w, at + ".final_layer_norm", x)))
    return x + _linear(w, at + ".fc2", h)


def _conv(w, at, x, stride):
    """x: (channels, time); kernel of 3, one step of padding on each side."""
    k, b = w[f"model.{at}.weight"], w[f"model.{at}.bias"]
    x = np.pad(x, ((0, 0), (1, 1)))
    out = sum(k[:, :, i] @ x[:, i:x.shape[1] - 2 + i] for i in range(3))
    return out[:, ::stride] + b[:, None]


def encode(w, features):
    """features: (128, 3000) -> (1500, D)."""
    x = _gelu(_conv(w, "encoder.conv1", features, 1))
    x = _gelu(_conv(w, "encoder.conv2", x, 2)).T + w["model.encoder.embed_positions.weight"]
    for i in range(ENC):
        x = _block(w, f"encoder.layers.{i}", x)
    return _norm(w, "encoder.layer_norm", x)


def next_scores(w, encoded, tokens):
    """The score of every word as the one after `tokens`."""
    x = w["model.decoder.embed_tokens.weight"][tokens] + w["model.decoder.embed_positions.weight"][:len(tokens)]
    for i in range(DEC):
        x = _block(w, f"decoder.layers.{i}", x, encoded)
    return _norm(w, "decoder.layer_norm", x)[-1] @ w["model.decoder.embed_tokens.weight"].T
