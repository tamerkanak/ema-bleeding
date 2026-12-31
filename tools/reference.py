"""Record what the official ema-lightning package computes, stage by stage, for the parity tests.

    python tools/reference.py ema.pt decoder.pt reference.safetensors "Merhaba dünya." "Bugün 3 paket geldi."

Every sentence is spoken with seed 0 on the CPU. For piece `i` the file holds the tensors below as float32;
its metadata holds the pieces' texts and seeds.

    i.ids       letters                         i.h        text features         i.dur   frames per letter
    i.fw, i.fp  word and position of a frame    i.cond     aligner output        i.noise four draws of noise
    i.latents   the four steps' result          i.audio    the piece decoded as a whole
    i.official  the piece decoded in windows of 100 frames, as `EMA.say` does it

Needs ema-lightning (1.3.0) and safetensors.
"""
import argparse
import json

import torch
from safetensors.torch import save_file

from ema_lightning.api import EMA
from ema_lightning.decoder import load_decoder
from ema_lightning.engine import windows
from ema_lightning.frontend import Frontend
from ema_lightning.model import load_acoustic


@torch.no_grad()
def record(tts, text, speed):
    engine, out = tts._engine, []
    for piece in tts._pieces(text, speed, 0):
        kept = {}
        hook = engine.model.aligner.register_forward_hook(lambda _m, _a, result: kept.update(cond=result[0]))
        engine.plan([piece], speed)
        engine.think([piece])
        hook.remove()
        out.append((piece, {
            "ids": piece.ids, "h": piece.h, "dur": piece.dur, "fw": piece.fw, "fp": piece.fp, "cond": kept["cond"],
            "noise": engine.noise(piece), "latents": piece.latents,
            "audio": engine.decoder(piece.latents.T[None])[0],
            "official": torch.cat([engine.decode([(piece, span)])[0] for span in windows(piece.frames)]),
        }))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ema")
    ap.add_argument("decoder")
    ap.add_argument("out")
    ap.add_argument("text", nargs="+")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    model = load_acoustic(args.ema, "cpu")
    tts = EMA._from_parts(model, load_decoder(args.decoder, "cpu"), Frontend(model.vocab), "cpu")
    tensors, pieces = {}, []
    for text in args.text:
        for piece, kept in record(tts, text, args.speed):
            i = len(pieces)
            pieces.append({"source": text, "text": piece.text, "seed": piece.seed, "pause": piece.pause,
                           "speed": args.speed, "frames": piece.frames})
            tensors.update({f"{i}.{k}": v.to(torch.float32).contiguous().clone() for k, v in kept.items()})
    save_file(tensors, args.out, metadata={"pieces": json.dumps(pieces, ensure_ascii=False), "torch": torch.__version__})
    print(f"{args.out}: {len(pieces)} pieces, {sum(p['frames'] for p in pieces) / 25:.2f} s of speech")


if __name__ == "__main__":
    main()
