# EMA Bleeding

EMA Lightning, the Turkish text-to-speech model, rewritten in [Blood](https://github.com/anomalyco/blood). One small
program that speaks: no Python, no PyTorch, no GPU.

**English** · [Türkçe](README.tr.md)

[![CI](https://github.com/tamerkanak/ema-bleeding/actions/workflows/ci.yml/badge.svg)](https://github.com/tamerkanak/ema-bleeding/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/tamerkanak/ema-bleeding)](https://github.com/tamerkanak/ema-bleeding/releases/latest)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Weights](https://img.shields.io/badge/weights-Hugging%20Face-yellow)](https://huggingface.co/tamerkanak/ema-bleeding)

![Time to make 75 seconds of Turkish speech on four threads of a laptop: ema-bleeding, written in Blood, 2.4 s; the same model on ONNX Runtime, 5.0 s; ema-lightning on PyTorch, 11.9 s](docs/demo.gif)

[EMA Lightning](https://huggingface.co/canberkkkkkk/ema-lightning), by Canberk Aslan, is a small model (8.6 million
parameters) that reads Turkish aloud at 48 kHz. This project is an independent port of everything it needs: the front
end that reads numbers, dates and abbreviations out, the acoustic model, the decoder, and the matrix kernels under
them. It runs the same weights and makes the same sound, with much less work:

| A sentence at a time on a 2017 laptop, 4 threads | ema-lightning 1.3.0, PyTorch | [ema-lightning-onnx](https://huggingface.co/ozcancelik/ema-lightning-onnx), ONNX Runtime | ema-bleeding |
|---|---|---|---|
| Speed | 6.3× real time | 15.2× real time | **31.1× real time** |
| First sound of a stream | 249 ms | 133 ms | **70 ms** |
| Processor time for a second of speech | 575 ms | 182 ms | **94 ms** |
| Memory at its peak | 431 MB | 172 MB | **62 MB** |
| Time to start | 4.5 s | 1.6 s | **0.09 s** |

That is about 5 times as fast as PyTorch and twice as fast as ONNX Runtime, in less memory than either.

On a new server processor, where PyTorch has faster instructions to use, the lead over PyTorch is 2.7 to 3.5 times, and
the memory a twelfth. ONNX Runtime was not measured there. [How this was measured](docs/benchmarks.md), and how to
measure your own computer.

**Listen to it** [on Hugging Face](https://huggingface.co/tamerkanak/ema-bleeding#listen), or download the samples:
[a delivery notice](docs/samples/kargo.wav), [a story](docs/samples/liman.wav), [a question](docs/samples/soru.wav).

## Try it

Download the archive for your computer. It holds the program and the weights, about 33 MB in all.

| Windows 10 or 11, x64 | Linux, x64, any distribution | macOS 15 or newer, Apple silicon |
|---|---|---|
| [ema-bleeding-windows-x64.zip](https://github.com/tamerkanak/ema-bleeding/releases/latest/download/ema-bleeding-windows-x64.zip) | [ema-bleeding-linux-x64.tar.gz](https://github.com/tamerkanak/ema-bleeding/releases/latest/download/ema-bleeding-linux-x64.tar.gz) | [ema-bleeding-macos-arm64.tar.gz](https://github.com/tamerkanak/ema-bleeding/releases/latest/download/ema-bleeding-macos-arm64.tar.gz) |

Unpack it, open a terminal in the folder, and let it speak:

```sh
./ema-bleeding -o merhaba.wav "Merhaba! Siparişiniz bugün 14.30'da teslim edilecek, tutarı 1.249,90 TL."
```

On Windows the program is `.\ema-bleeding.exe`. The programs are not signed: on macOS, run
`xattr -d com.apple.quarantine ema-bleeding` once before the first start, and Windows may ask whether you trust it.

## Use it

```sh
ema-bleeding -f haber.txt -o haber.wav             # a text file of any length
ema-bleeding --speed 1.2 --seed 7 -o a.wav "..."   # faster, and another reading of the same text
ema-bleeding --rate 8000 -o telefon.wav "..."      # 48000, 24000, 16000 or 8000 samples per second
ema-bleeding --normalize "Saat 14.30'da"           # only show how a text is read: saat on dört otuzda
```

`--raw` writes bare 16-bit samples to standard output while they are being made, so playback can start at once:

```sh
ema-bleeding --raw "Bu ses siz dinlerken üretiliyor." | ffplay -autoexit -nodisp -f s16le -ar 48000 -ch_layout mono -
```

**From Python**, without installing anything:

```python
import subprocess
pcm = subprocess.run(["./ema-bleeding", "--raw", "-q", "Merhaba!"], stdout=subprocess.PIPE, check=True).stdout
```

**In a Blood program**, the engine is a package without dependencies:

```sh
blood pkg add github:tamerkanak/ema-bleeding@v0.1.0 --path ema --caps .Fs,.Scheduler
```

```rust
let voice = ema.Voice.open("ema-lightning.safetensors")?
let samples = voice.say("Merhaba, nasılsınız?", ema.Settings {})?

// Or part by part, for playing while the rest is made:
let speech = voice.speech("Uzun bir metin...", ema.Settings { rate: 16000 })?
while speech.next(voice) is .Some(part) { play(part) }
```

[examples/hello.blood](examples/hello.blood) is a complete program.

## Is it the same sound?

The weights are the original ones, in full precision. Nothing is quantized, pruned or skipped, and the noise behind a
seed is the noise PyTorch draws for it, so a seed gives the same reading in both programs. The samples are not equal
to the last bit: every sum is rounded, and the two programs add up in a different order. PyTorch's own samples change
for the same reason when it runs on another number of threads. So the question is how far each of them is from the
exact sound, which the original model gives in double precision. [tools/compare.py](tools/compare.py) measures that:

- **Sound**, over the 495 sentences of [Freya-TR-Eval](https://huggingface.co/datasets/freyavoice/freya-tr-eval):
  98.75% of this engine's 16-bit samples equal the exact ones, and 98.68% of PyTorch's. Nearly all others are one
  step out of 65,536 off.
- **Text**: all 495 sentences are read out the same way, and so are 99.4% of 5,000 made-up sentences full of dates,
  prices, phone numbers and units.

[The benchmarks](docs/benchmarks.md#sound) have the details. This engine gives the same bits on every computer and on
any number of threads.

## Limits

- The model speaks Turkish only, with one voice.
- This engine runs on the processor. If you have a GPU, or hundreds of texts to speak at once, use
  [the original](https://github.com/canberk7/ema-lightning): it batches them.
- x64 processors need AVX2 and FMA, which Intel has had since 2013 and AMD since 2015.
- The original also tells when each word is spoken. This one does not yet.
- Blood is young and changes often. The repository pins the version it builds with.

## Build it

You need [Blood 0.0.29](https://github.com/anomalyco/blood#get-started) with Clang, and the
[weights](https://huggingface.co/tamerkanak/ema-bleeding/resolve/main/ema-lightning.safetensors) next to the program.

```sh
git clone https://github.com/tamerkanak/ema-bleeding && cd ema-bleeding
blood build ema_bleeding.main -o ema-bleeding
blood test
```

The Linux program in the archive brings its own C library, so that it runs on every distribution. One that you build
yourself is 6 to 8% faster.

To make the weight file from the original checkpoints, and to run the tests that compare every stage with the original, see
[CONTRIBUTING.md](CONTRIBUTING.md). [How it works](docs/how-it-works.md) explains where the speed comes from.

## Credits and license

The model, its weights and its voice are the work of Canberk Aslan: [model card](https://huggingface.co/canberkkkkkk/ema-lightning),
[source](https://github.com/canberk7/ema-lightning). If you use them in research, cite
[EMA Lightning](https://github.com/canberk7/ema-lightning/blob/main/CITATION.cff). The reading rules follow
[normalizer-tr](https://github.com/erdemtuna/normalizer-tr) by Erdem Tuna. This is not an official release of either
project.

Everything here is under the [Apache License 2.0](LICENSE), like both of them; see [NOTICE](NOTICE). The voice is
synthetic. Say so wherever listeners could take it for a recording of a person.
