"""Rewrites the downloaded Hinglish model into the form the speech engine (faster-whisper) reads.

Oriserve publishes Whisper-Hindi2Hinglish-Apex as Transformers weights (model.safetensors); faster-whisper reads
CTranslate2 files. CTranslate2's own converter needs PyTorch and Transformers, several hundred MB used once, so the
same steps are done here with numpy: read each weight, put it in its place, save. Nothing is retrained. The weights
are only rewritten, at 16-bit precision."""
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

# Which attention heads line words up with the sound. These are Whisper large-v3-turbo's (OpenAI's own list), used
# when the downloaded model doesn't name its own.
TURBO_ALIGNMENT_HEADS = [[2, 4], [2, 11], [3, 3], [3, 6], [3, 11], [3, 14]]
BEGIN_SUPPRESS = [220, 50257]            # a clip's text never starts with a space or "end of text"


def read_weights(path) -> dict:
    """{name: 16-bit array} from a .safetensors file: 8 bytes giving the header's length, a JSON header that says
    where each weight is, then the numbers themselves. Only numbers are read; the file cannot run anything."""
    path = Path(path)
    size = path.stat().st_size
    out = {}
    with open(path, "rb") as f:
        first = f.read(8)
        n = struct.unpack("<Q", first)[0] if len(first) == 8 else 0
        if not 2 <= n <= min(size - 8, 100_000_000):
            raise ValueError(f"{path.name} is not a model file, or it is damaged.")
        header = json.loads(f.read(n))
        start = 8 + n
        for name, info in header.items():
            if name == "__metadata__":
                continue
            a, b = info["data_offsets"]
            if not 0 <= a <= b <= size - start:
                raise ValueError(f"{path.name} is incomplete or damaged.")
            f.seek(start + a)
            raw = f.read(b - a)
            kind = info["dtype"]
            if kind == "F16":
                arr = np.frombuffer(raw, "<f2")
            elif kind == "F32":
                arr = np.frombuffer(raw, "<f4").astype(np.float16)
            elif kind == "BF16":                  # numpy has no bfloat16: it is the top half of a 32-bit number
                arr = (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32).astype(np.float16)
            else:
                continue                          # whole numbers (counters) are not weights
            out[name.removeprefix("model.")] = arr.reshape(info["shape"])
    return out


def vocabulary(tokenizer_file, size: int) -> list:
    """Every token the model can write, in order. The time marks (<|0.00|> to <|30.00|>) are added when the word
    list doesn't carry them."""
    from tokenizers import Tokenizer
    found = sorted(Tokenizer.from_file(str(tokenizer_file)).get_vocab(with_added_tokens=True).items(), key=lambda kv: kv[1])
    found = [(t, i) for t, i in found if i < size]
    if any(i != at for at, (_t, i) in enumerate(found)):
        raise ValueError("The model's word list has gaps in it.")
    tokens = [t for t, _i in found]
    tokens += ["<|%.2f|>" % (i * 0.02) for i in range(size - len(tokens))]
    return tokens


def _place(spec, weights: dict, enc_layers: int, dec_layers: int):
    """Puts every weight where CTranslate2 expects it (what its own converter does for Whisper)."""
    def need(name):
        if name not in weights:
            raise ValueError(f"The model file is missing the part {name}.")
        return weights[name]

    def linear(part, name):
        part.weight = need(name + ".weight")
        if name + ".bias" in weights:
            part.bias = weights[name + ".bias"]

    def norm(part, name):
        part.gamma = need(name + ".weight")
        part.beta = need(name + ".bias")

    def joined(part, names):                      # queries, keys and values are kept as one block
        blocks = [need(n + ".weight") for n in names]
        part.weight = np.concatenate(blocks)
        if any(n + ".bias" in weights for n in names):
            part.bias = np.concatenate([weights[n + ".bias"] if n + ".bias" in weights
                                        else np.zeros(blk.shape[0], blk.dtype) for n, blk in zip(names, blocks)])

    def self_attention(part, at):
        joined(part.linear[0], [f"{at}.self_attn.{x}_proj" for x in "qkv"])
        linear(part.linear[-1], f"{at}.self_attn.out_proj")
        norm(part.layer_norm, f"{at}.self_attn_layer_norm")

    def feed_forward(part, at):
        linear(part.linear_0, f"{at}.fc1")
        linear(part.linear_1, f"{at}.fc2")
        norm(part.layer_norm, f"{at}.final_layer_norm")

    enc, dec = spec.encoder, spec.decoder
    linear(enc.conv1, "encoder.conv1")
    linear(enc.conv2, "encoder.conv2")
    enc.position_encodings.encodings = need("encoder.embed_positions.weight")
    norm(enc.layer_norm, "encoder.layer_norm")
    for i in range(enc_layers):
        at = f"encoder.layers.{i}"
        self_attention(enc.layer[i].self_attention, at)
        feed_forward(enc.layer[i].ffn, at)

    dec.embeddings.weight = need("decoder.embed_tokens.weight")
    dec.position_encodings.encodings = need("decoder.embed_positions.weight")
    norm(dec.layer_norm, "decoder.layer_norm")
    for i in range(dec_layers):
        at = f"decoder.layers.{i}"
        layer = dec.layer[i]
        self_attention(layer.self_attention, at)
        joined(layer.attention.linear[0], [f"{at}.encoder_attn.q_proj"])
        joined(layer.attention.linear[1], [f"{at}.encoder_attn.k_proj", f"{at}.encoder_attn.v_proj"])
        linear(layer.attention.linear[-1], f"{at}.encoder_attn.out_proj")
        norm(layer.attention.layer_norm, f"{at}.encoder_attn_layer_norm")
        feed_forward(layer.ffn, at)
    # the output layer is usually the word embeddings used backwards, and then isn't stored twice
    dec.projection.weight = weights.get("proj_out.weight", weights["decoder.embed_tokens.weight"])


def _read_json(path) -> dict:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def convert(source, out) -> None:
    """source: a folder with config.json, the .safetensors file(s), tokenizer.json and, if the model has one,
    generation_config.json. out: a new folder, written with everything faster-whisper needs."""
    from ctranslate2.specs import whisper_spec
    source, out = Path(source), Path(out)
    config, gen = _read_json(source / "config.json"), _read_json(source / "generation_config.json")
    if config.get("model_type") != "whisper":
        raise ValueError("The downloaded model is not a Whisper model.")
    weights = {}
    for f in sorted(source.glob("*.safetensors")):
        weights.update(read_weights(f))
    enc_layers, dec_layers = config["encoder_layers"], config["decoder_layers"]
    dec_heads = config["decoder_attention_heads"]
    spec = whisper_spec.WhisperSpec(enc_layers, config["encoder_attention_heads"], dec_layers, dec_heads)
    _place(spec, weights, enc_layers, dec_layers)

    tokens = vocabulary(source / "tokenizer.json", config["vocab_size"])
    spec.register_vocabulary(tokens)
    heads = gen.get("alignment_heads") or (TURBO_ALIGNMENT_HEADS if (dec_layers, dec_heads) == (4, 20) else
                                           [[l, h] for l in range(dec_layers // 2, dec_layers) for h in range(dec_heads)])
    spec.config.alignment_heads = heads
    spec.config.suppress_ids = gen.get("suppress_tokens") or config.get("suppress_tokens") or []
    spec.config.suppress_ids_begin = gen.get("begin_suppress_tokens") or config.get("begin_suppress_tokens") or BEGIN_SUPPRESS
    spec.config.lang_ids = (sorted(gen["lang_to_id"].values()) if gen.get("lang_to_id") else
                            [i for i, t in enumerate(tokens) if re.fullmatch(r"<\|[a-z]{2,3}\|>", t)])
    spec.validate()
    spec.optimize("float16")
    out.mkdir(parents=True, exist_ok=True)
    spec.save(str(out))
    (out / "tokenizer.json").write_bytes((source / "tokenizer.json").read_bytes())
    (out / "preprocessor_config.json").write_text(json.dumps(
        {"feature_size": config.get("num_mel_bins", 80), "sampling_rate": 16000, "hop_length": 160,
         "chunk_length": 30, "n_fft": 400}), encoding="utf-8")


def main(argv) -> int:
    """python -m studio.hinglish_convert <downloaded folder> <new folder>"""
    from .hinglish import BAD_FILES
    try:
        convert(argv[0], argv[1])
    except (ValueError, KeyError) as e:           # a part missing or damaged
        print(f"The downloaded model can't be used: {e}", file=sys.stderr)
        return BAD_FILES
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
