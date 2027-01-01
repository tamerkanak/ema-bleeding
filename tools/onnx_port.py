"""EMA Lightning on ONNX Runtime, without PyTorch.

    pip install ema-lightning==1.3.0 normalizer-tr==0.11.1 onnxruntime==1.32.0

Of a dozen conversions this is the one that the most projects on GitHub refer to, ozcancelik/ema-lightning-onnx. It
consists of three graphs with the original weights in single precision: letters to features and durations, then with
noise to latents, then to sound. What happens between them is left to the caller, and here it follows the conversion's
own `export/verify.py` and `web/tts.js`. Texts are read out by the official package's front end, which does not need
PyTorch, so that all engines speak the same letters.
"""
import importlib.util
import json
import os
import sys
import types

import numpy as np

REPO, REVISION = "ozcancelik/ema-lightning-onnx", "13c431db0356b2f7fafb1247cd823ec0d777c820"
GRAPHS = ("text", "sound", "decoder")
FIRST_WINDOW, WINDOW, CONTEXT = 25, 100, 8  # frames that are decoded at a time, and on each side of them
MAX_WORD_FRAMES, MAX_FRAMES = 250, 3000


def download():
    """The folder with the files of the conversion."""
    from huggingface_hub import hf_hub_download
    paths = [hf_hub_download(REPO, name, revision=REVISION) for name in ("meta.json", *(f"{g}.onnx" for g in GRAPHS))]
    return os.path.dirname(paths[0])


def front_end():
    """`Frontend` and `chunk` of the official package. Importing them the usual way would load PyTorch too."""
    if "ema_lightning" not in sys.modules:
        package = types.ModuleType("ema_lightning")
        package.__path__ = importlib.util.find_spec("ema_lightning").submodule_search_locations
        sys.modules["ema_lightning"] = package
    from ema_lightning.chunker import chunk
    from ema_lightning.frontend import Frontend
    return Frontend, chunk


def timeline(text, lasts):
    """The word of every letter and of every frame, then the position of every letter and of every frame.

    `lasts` tells how many frames each letter takes. Positions are counted in letters from the start of the text.
    """
    starts = [i for i, ch in enumerate(text) if ch != " " and (i == 0 or text[i - 1] == " ")]
    first = np.array([0, *starts[1:]])  # the first letter of every word; a space belongs to the word before it
    letters = np.diff([*first, len(text)])
    letter_word = np.repeat(np.arange(len(first)), letters)
    lasts = lasts.astype(np.float64)
    frames = np.add.reduceat(lasts, first).round().clip(1, MAX_WORD_FRAMES).astype(np.int64)
    frame_word = np.repeat(np.arange(len(first)), frames)[:MAX_FRAMES]
    inside = (np.arange(len(frame_word)) - (frames.cumsum() - frames)[frame_word]) / frames[frame_word]
    lasts = lasts.clip(1e-4)
    word = np.add.reduceat(lasts, first)
    middle = ((lasts.cumsum() - lasts / 2 - (word.cumsum() - word)[letter_word]) / word[letter_word]).clip(0, 1)
    return (letter_word, frame_word, (first[letter_word] + middle * letters[letter_word]).astype(np.float32),
            (first[frame_word] + inside * letters[frame_word]).astype(np.float32))


def any_noise(piece, shape):
    """Noise for a piece of a text, by its number. It is not what PyTorch draws, but takes as long to speak."""
    return np.random.default_rng(piece).standard_normal(shape, np.float32)


class Port:
    def __init__(self, folder, threads):
        import onnxruntime
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        # Idle threads sleep. By default they keep their cores busy for a while, and each graph has threads of its own,
        # so those of one graph slow the next one down.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.text, self.sound, self.decoder = (
            onnxruntime.InferenceSession(os.path.join(folder, f"{name}.onnx"), options, providers=["CPUExecutionProvider"])
            for name in GRAPHS)
        with open(os.path.join(folder, "meta.json"), encoding="utf-8") as file:
            meta = json.load(file)
        self.steps, self.width, self.hop, self.rate = len(meta["times"]), meta["latent_dim"], meta["hop"], meta["sample_rate"]
        self.ids = {ch: i for i, ch in enumerate(meta["vocab"])}
        frontend, self.chunk = front_end()
        self.front = frontend(meta["vocab"])

    def stream(self, text, noise=any_noise, first=FIRST_WINDOW):
        """The samples part by part, cut as the official package cuts them: one second first, then four at a time."""
        for i, (piece, pause) in enumerate(self.chunk(self.front(text), 1.0)):
            ids = np.array([[self.ids.get(ch, 1) for ch in piece]], np.int64)
            features, lasts = self.text.run(None, {"ids": ids})
            letter_word, frame_word, letter_at, frame_at = timeline(piece, lasts[0])
            frames = len(frame_word)
            latents, = self.sound.run(None, {
                "h": features, "cw": letter_word[None], "fw": frame_word[None], "cg": letter_at[None], "fg": frame_at[None],
                "noise": noise(i, (self.steps, frames, self.width))[None]})
            start, size = 0, first if i == 0 else WINDOW
            while start < frames:
                end = min(frames, start + size)
                a, b = max(0, start - CONTEXT), min(frames, end + CONTEXT)
                audio, = self.decoder.run(None, {"z": np.ascontiguousarray(latents[:, a:b].transpose(0, 2, 1))})
                yield audio[0, (start - a) * self.hop:(end - a) * self.hop]
                start, size = end, WINDOW
            if pause:
                yield np.zeros(round(pause * self.rate), np.float32)

    def say(self, text, noise=any_noise):
        """All samples of a text. Like the official `say`, this starts with four seconds: nobody waits for the first."""
        return np.concatenate(list(self.stream(text, noise, WINDOW)))
