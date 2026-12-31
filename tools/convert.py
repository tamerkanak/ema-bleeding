"""Convert the official EMA Lightning checkpoints to the single file ema-bleeding reads.

    python tools/convert.py ema.pt decoder.pt ema-lightning.safetensors

The conversion is lossless: every tensor stays float32. Three things change.

* Layout. Dense kernels are stored [in, out] and convolution kernels [tap, in, out], so the engine can
  copy sixteen outputs at a time straight into its packed panels.
* Weight norm. The decoder stores each kernel as a direction and a length; they are multiplied here once,
  exactly as the official loader does it.
* Container. The checkpoints are pickles. The output is safetensors, which holds numbers and a JSON header
  and cannot run code when it is opened.

Needs torch and safetensors. The checkpoints are at https://huggingface.co/canberkkkkkk/ema-lightning.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import torch
from safetensors.torch import save_file

FORMAT = "ema-bleeding/1"
OFFICIAL = {
    "95aec03dafbe0e1d69bca774ab597c779464729a14bc99bfcb52480090c7dfe6": "ema.pt, EMA Lightning 1.3.0",
    "9595819b173f411340f63d11332695121a97f8bf1f6d8b6fef0b21cf99c7ad67": "decoder.pt, EMA Lightning 1.3.0",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fuse_weight_norm(sd):
    """weight = g * v / |v|, the length taken over everything but the first axis."""
    out = {}
    for key, value in sd.items():
        if key.endswith("weight_g"):
            v = sd[key[:-1] + "v"]
            out[key[:-2]] = value * v / v.norm(dim=tuple(range(1, v.dim())), keepdim=True)
        elif not key.endswith("weight_v"):
            out[key] = value
    return out


def engine_layout(key, w):
    """[out, in] to [in, out], [out, in, tap] to [tap, in, out]; a transposed convolution starts [in, out, tap]."""
    if key.startswith("decoder.ups.") and w.dim() == 3:
        return w.permute(2, 0, 1)
    if key.endswith(".dw.weight"):  # depthwise, [channel, 1, tap] to [tap, channel]
        return w[:, 0].T
    if key.endswith("weight") and w.dim() == 3:
        return w.permute(2, 1, 0)
    if key.endswith("weight") and w.dim() == 2 and key != "text.emb.weight":
        return w.T
    if key == "aligner.frame_q":
        return w.flatten()
    return w.reshape(1) if w.dim() == 0 else w


def convert(acoustic, decoder):
    tensors = dict(acoustic["ema"])
    tensors.update({"decoder." + k: v for k, v in fuse_weight_norm(decoder["G"]).items()})
    return {k: engine_layout(k, v).to(torch.float32).contiguous().clone() for k, v in tensors.items()}


def check(cfg, dec):
    """The engine is written for this one architecture; refuse anything else instead of speaking noise."""
    want = {"d": 224, "n_layers": 6, "n_heads": 8, "latent_dim": 64, "text_conv": 4, "text_attn": 0, "align_heads": 4,
            "pos_scale": 4.0, "lookback": 1, "lookahead": 1, "dur_hidden": 256, "letter_pos": True, "shared_ada": True}
    want_dec = {"latent_dim": 64, "ch": 256, "rates": [8, 6, 5, 2, 2, 2], "kernels": [16, 12, 10, 4, 4, 4],
                "rb_kernels": [3, 5, 9], "rb_dilations": [[1, 3, 5]] * 3, "sr": 48000, "hop": 1920}
    wrong = [f"{k}: {got.get(k)!r}, expected {v!r}" for exp, got in ((want, cfg), (want_dec, dec))
             for k, v in exp.items() if got.get(k) != v]
    if wrong:
        raise SystemExit("unsupported checkpoint:\n  " + "\n  ".join(wrong))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ema", help="ema.pt, the acoustic model")
    ap.add_argument("decoder", help="decoder.pt, latents to audio")
    ap.add_argument("out", help="the .safetensors file to write")
    args = ap.parse_args()

    hashes = {name: sha256(path) for name, path in (("ema.pt", args.ema), ("decoder.pt", args.decoder))}
    for name, digest in hashes.items():
        print(f"{name}  {digest}  {OFFICIAL.get(digest, 'not a file this converter knows')}")
    acoustic = torch.load(args.ema, map_location="cpu", weights_only=True)
    decoder = torch.load(args.decoder, map_location="cpu", weights_only=True)
    check(acoustic["cfg"], decoder["cfg"])

    tensors = convert(acoustic, decoder)
    metadata = {
        "format": FORMAT,
        "model": "EMA Lightning by Canberk Aslan, https://huggingface.co/canberkkkkkk/ema-lightning",
        "license": "Apache-2.0",
        "vocab": json.dumps(list(acoustic["vocab"]), ensure_ascii=False),
        "times": json.dumps([float(t) for t in acoustic["cfg"]["distilled"]["times"]]),
        **{"sha256." + re.sub(r"\W", "_", name): digest for name, digest in hashes.items()},
    }
    save_file(tensors, args.out, metadata=metadata)
    count = sum(t.numel() for t in tensors.values())
    print(f"{args.out}: {len(tensors)} tensors, {count:,} float32 values, {Path(args.out).stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
