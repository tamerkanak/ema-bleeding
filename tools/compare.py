"""Compare a built ema-bleeding with the official package: how both read a text out, and the sound they make of it.

    pip install ema-lightning==1.3.0 normalizer-tr==0.11.1
    python tools/compare.py ./ema-bleeding ema.pt decoder.pt

The program must find its weights, next to it or through EMA_WEIGHTS; `ema.pt` and `decoder.pt` are the checkpoints
they were converted from. The sentences are the 495 of Freya-TR-Eval (CC BY 4.0), and for the text also made-up ones
full of dates, prices, phone numbers and the like.

Both engines round, each in its own way, and PyTorch rounds differently on another number of threads. So each is
compared with the exact sound: what the official model computes in double precision. All sound is compared as 16-bit
samples at 48 kHz, seed 0. All sentences take about half an hour; `--step 20` takes every twentieth. `--onnx` compares
the model on ONNX Runtime too, started from the same noise; it needs onnxruntime, see `onnx_port.py`.
"""
import argparse
import json
import random
import subprocess
import sys

from original import Exact, official  # first, because it sets up torch

import numpy as np
import torch
from huggingface_hub import hf_hub_download

WORDS = """bugün yarın dün akşam sabah hemen sonra önce çok daha en güzel büyük küçük yeni eski ev okul iş yol araba
kitap su hava İstanbul Ankara İzmir Türkiye Ayşe Mehmet Ali'nin Ankara'da İstanbul'a geldi gitti aldı verdi oldu var
yok ile ve ama çünkü için gibi kadar göre toplam yaklaşık fiyat ücret ödeme borç hesap müşteri sipariş teslim randevu
saatinde tarihinde günü ayında yılında""".split()
MONTHS = "Ocak Şubat Mart Nisan Mayıs Haziran Temmuz Ağustos Eylül Ekim Kasım Aralık".split()
SUFFIXES = "de da te ta den dan ten tan e a ye ya i ı u ü yi yı in ın un ün nin nın si sı lik lık ler lar yle yla".split()
CURRENCIES = "TL ₺ $ € £ USD EUR dolar euro lira".split()
UNITS = "kg g km m cm mm L ml GB MB TB sa dk sn km/sa m/s m² m³ °C kWh kW W V Hz GHz MHz ton adet kişi gün saat mg".split()
COUNTED = "kat sınıf sayfa gün hafta yıl yüzyıl madde bölüm sıra kez taksit ay dönem cadde sokak maç tur soru".split()
SHORT = "Dr. Prof. Doç. Av. vb. vs. TBMM TRT TÜBİTAK SGK KDV THY NATO AB ABD PDF SMS T.C. Sn. PTT GPS USB IBAN EFT A.Ş.".split()
FOREIGN = "Google GitHub iPhone YouTube WhatsApp Instagram Microsoft Windows Python Netflix Linux Android Wi-Fi Bluetooth".split()
WEB = """info@example.com www.ornek.com https://ornek.com/sayfa?id=5 ornek.com.tr destek@banka.com.tr #gündem""".split()
WRAPPED = ["{}"] * 6 + ["({})", '"{}"', "“{}”", "'{}'", "{},", "{};", "{}:", "{}…"]


def made_up(count, seed=1):
    """Sentences that mix plain words with what a text front end has to read out."""
    r = random.Random(seed)
    pick, n = r.choice, r.randint

    def number():
        return pick([f"{n(0, 99)}", f"{n(100, 99999)}", f"{n(1, 999)}.{n(0, 999):03d}", f"{n(0, 99)},{n(1, 99)}",
                     f"{n(1, 99)}.{n(0, 999):03d}.{n(0, 999):03d}", f"{n(1, 999)}.{n(0, 999):03d},{n(0, 99):02d}"])

    def date():
        d, m, y = n(1, 28), n(1, 12), n(1990, 2030)
        return pick([f"{d:02d}.{m:02d}.{y}", f"{d}.{m}.{y}", f"{d:02d}/{m:02d}/{y}", f"{y}-{m:02d}-{d:02d}",
                     f"{d} {MONTHS[m - 1]} {y}", f"{d}-{n(d, 30)} {MONTHS[m - 1]}", f"{MONTHS[m - 1]} {y}"])

    def clock():
        h, m = n(0, 23), n(0, 59)
        return pick([f"{h:02d}.{m:02d}", f"{h:02d}:{m:02d}", f"saat {h}", f"saat {h:02d}.{m:02d}", f"{h:02d}:{m:02d}:{n(0, 59):02d}",
                     f"{h:02d}.{m:02d}-{n(0, 23):02d}.{n(0, 59):02d}"])

    def money():
        k = pick(CURRENCIES)
        return pick([f"{number()} {k}", f"{number()}{k}", f"{n(1, 99)},{n(1, 9)} {pick(['milyon', 'milyar'])} {k}",
                     f"{n(5, 50)}-{n(51, 99)} {k}"])

    def unit():
        return pick([f"{number()} {pick(UNITS)}", f"{number()}{pick(UNITS)}", f"{n(5, 50)}-{n(51, 99)} {pick(UNITS)}"])

    def percent():
        return pick([f"%{number()}", f"yüzde {number()}", f"%{n(1, 40)}-{n(41, 99)}", f"%{n(0, 99)},{n(1, 9)}"])

    def ordinal():
        return pick([f"{n(1, 120)}. {pick(COUNTED)}", f"{pick('I II III IV V VI VII VIII IX X XI XIX XX XXI'.split())}. {pick(COUNTED)}",
                     f"{n(1, 30)}'{pick(['inci', 'ıncı', 'uncu', 'üncü'])} {pick(COUNTED)}"])

    def phone():
        a, b, c, d = n(500, 559), n(100, 999), n(10, 99), n(10, 99)
        return pick([f"0{a} {b} {c} {d}", f"0({a}) {b} {c} {d}", f"+90 {a} {b} {c} {d}", f"0{a}{b}{c}{d}", f"0212 {b} {c} {d}",
                     f"444 {n(0, 9)} {b}"])

    def code():
        return pick([f"{pick('ABCDEFKTMZ')}{n(1, 99)}", f"COVID-{n(1, 40)}", f"{n(2, 6)}G", f"v{n(1, 9)}.{n(0, 9)}", f"{n(1, 9)}/{n(2, 12)}",
                     f"doğrulama kodu: {n(1000, 999999)}", f"{n(1, 99)} + {n(1, 99)} = {n(1, 99)}", f"{n(2, 50)} x {n(2, 50)}",
                     f"{n(10, 81)} {pick('ABCDEFGHKLMN')}{pick('ABCDEFGHKLMN')} {n(100, 9999)}", f"{n(1, 9)}-{n(0, 9)}"])

    kinds = [number, date, clock, money, unit, percent, ordinal, phone, code,
             lambda: pick(SHORT), lambda: pick(FOREIGN), lambda: pick(WEB)]
    out = {}
    while len(out) < count:
        words = []
        for _ in range(n(1, 3)):
            words += [pick(WORDS) for _ in range(n(0, 3))]
            ending = "'" + pick(SUFFIXES) if r.random() < 0.3 else ""
            words.append(pick(WRAPPED).format(pick(kinds)() + ending))
        words += [pick(WORDS) for _ in range(n(0, 2))]
        out[" ".join(words) + pick([".", ".", ".", "!", "?", ""])] = None
    return list(out)


def compare_text(program, front, sentences, name, show):
    answer = subprocess.run([program, "--normalize"], input="\n".join(sentences).encode(), stdout=subprocess.PIPE, check=True)
    ours = answer.stdout.decode().split("\n")[:-1]
    different = [(t, a, b) for t, a, b in zip(sentences, map(front, sentences), ours, strict=True) if a != b]
    same = len(sentences) - len(different)
    print(f"{name}: {same} of {len(sentences)} ({100 * same / len(sentences):.2f}%) are read out the same way")
    for text, a, b in different[:show]:
        print(f"  {text}\n    ema-lightning {a}\n    ema-bleeding     {b}")


def sixteen(audio):
    return (np.clip(audio, -1, 1) * 32767).round().astype(np.int32)


@torch.no_grad()
def exact(tts, engine, text):
    """The samples of `text` in double precision, every piece decoded as a whole."""
    parts = []
    for piece in tts._pieces(text, 1.0, 0):
        engine.plan([piece], 1.0)
        engine.think([piece])
        parts += [engine.decode([(piece, (0, piece.frames))])[0].numpy(), np.zeros(round(piece.pause * 48000))]
    return np.concatenate(parts)


class Gap:
    """How far samples are from those they should be."""

    def __init__(self):
        self.steps, self.decibels = np.zeros(65536, np.int64), []

    def add(self, got, want, signal):
        if len(got) != len(want):
            raise SystemExit(f"{len(got)} samples instead of {len(want)}")
        self.steps += np.bincount(np.abs(got - want), minlength=65536)
        noise = got / 32767 - signal
        self.decibels.append(10 * np.log10((signal ** 2).sum() / max((noise ** 2).sum(), 1e-30)))

    def __str__(self):
        share, (least, low, middle) = 100 * self.steps / self.steps.sum(), np.percentile(self.decibels, [0, 1, 50])
        return (f"{share[0]:.2f}% of the samples are equal, {share[1]:.2f}% one step apart, {share[2:].sum():.3f}% further, at most "
                f"{np.flatnonzero(self.steps)[-1]} steps; signal to noise {middle:.1f} dB, in the worst 1% of sentences under "
                f"{low:.1f} dB, least {least:.1f} dB")


def noise(piece, shape):
    """What the official package draws for a piece of a text with seed 0."""
    return torch.randn(shape, generator=torch.Generator().manual_seed(piece)).numpy()


def compare_sound(program, ema, decoder, sentences, onnx):
    voices = {}
    for threads in (4, 1):
        # The package works in a thread of its own, which keeps the number that is set when it first speaks.
        torch.set_num_threads(threads)
        voices[threads] = official(ema, decoder)
        voices[threads].say("Merhaba.", seed=0)
    torch.set_num_threads(4)
    engine = Exact(ema, decoder)
    others = {"ema-lightning on four threads": lambda text: voices[4].say(text, seed=0).audio,
              "ema-lightning on one thread": lambda text: voices[1].say(text, seed=0).audio}
    if onnx:
        from onnx_port import Port, download
        port = Port(download(), 4)
        others["ema-lightning-onnx"] = lambda text: port.say(text, noise)
    gaps = {name: Gap() for name in ("ema-bleeding", *others, "the exact sound itself, rounded to 16 bits")}
    direct, seconds = Gap(), 0
    for i, text in enumerate(sentences):
        print(f"\rsentence {i + 1} of {len(sentences)}", end="", file=sys.stderr)
        signal = exact(voices[4], engine, text)
        made = subprocess.run([program, "--raw", "--quiet", text], stdout=subprocess.PIPE, check=True).stdout
        ours, theirs = np.frombuffer(made, "<i2").astype(np.int32), [say(text) for say in others.values()]
        for gap, got in zip(gaps.values(), (ours, *map(sixteen, theirs), sixteen(signal)), strict=True):
            gap.add(got, sixteen(signal), signal)
        direct.add(ours, sixteen(theirs[0]), theirs[0].astype(np.float64))
        seconds += len(signal) / 48000
    print(file=sys.stderr)
    print(f"Sound: {len(sentences)} sentences, {seconds:.0f} s, against the official model in double precision")
    for name, gap in gaps.items():
        print(f"  {name}: {gap}")
    for name in others:
        closer = sum(a > b for a, b in zip(gaps["ema-bleeding"].decibels, gaps[name].decibels, strict=True))
        print(f"  ema-bleeding is closer than {name} in {closer} sentences")
    print(f"ema-bleeding against ema-lightning on four threads: {direct}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("program", help="the built ema-bleeding")
    parser.add_argument("ema")
    parser.add_argument("decoder")
    parser.add_argument("--made-up", type=int, default=5000, metavar="N", help="made-up sentences to read out")
    parser.add_argument("--step", type=int, default=1, help="compare the sound of every STEP-th sentence")
    parser.add_argument("--show", type=int, default=0, metavar="N", help="print the first N differences of each kind")
    parser.add_argument("--onnx", action="store_true", help="compare the sound of the model on ONNX Runtime too")
    args = parser.parse_args()
    path = hf_hub_download("freyavoice/freya-tr-eval", "freya_tr_eval.jsonl", repo_type="dataset",
                           revision="1c30761fce1b60997bb82fdf88b86dafefad0f72")
    with open(path, encoding="utf-8") as lines:
        sentences = [json.loads(line)["text"] for line in lines]
    front = official(args.ema, args.decoder)._frontend
    compare_text(args.program, front, sentences, "Freya-TR-Eval", args.show)
    if args.made_up:
        compare_text(args.program, front, made_up(args.made_up), "Made-up sentences", args.show)
    compare_sound(args.program, args.ema, args.decoder, sentences[::args.step], args.onnx)


if __name__ == "__main__":
    main()
