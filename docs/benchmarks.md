# Benchmarks

How this engine compares with the original package, [ema-lightning 1.3.0](https://github.com/canberk7/ema-lightning) on
PyTorch 2.11.0, and with the same model on ONNX Runtime 1.32.0,
[ema-lightning-onnx](https://huggingface.co/ozcancelik/ema-lightning-onnx). Measured with version 0.1.0 in January 2027.
Everything on this page can be [repeated](#repeat-it).

## Speed and memory

A laptop from 2017, with an Intel Core i7-7700HQ of four cores and 32 GB of memory, on Windows 10. It was in normal use, with
a browser open:

|  | ema-lightning | ema-lightning-onnx | ema-bleeding | ratio to ema-lightning (95% interval) | ratio to ema-lightning-onnx (95% interval) |
| --- | --- | --- | --- | --- | --- |
| Speed, 1 thread | 3.8× real time | 8.0× real time | 16.8× real time | 4.4 (4.2–4.6) | 2.1 (2.0–2.2) |
| First sound, 1 thread | 346 ms | 187 ms | 93 ms | 3.6 (3.4–3.8) | 2.0 (1.9–2.2) |
| Processor time per second of speech, 1 thread | 248 ms | 122 ms | 58 ms | 4.3 (4.1–4.5) | 2.1 (2.0–2.2) |
| Peak memory, 1 thread | 478 MB | 170 MB | 48 MB | 10.0 | 3.5 |
| Speed, 4 threads | 6.3× real time | 15.2× real time | 31.1× real time | 4.9 (4.6–5.3) | 2.0 (1.9–2.2) |
| First sound, 4 threads | 249 ms | 133 ms | 70 ms | 3.5 (3.2–3.8) | 1.9 (1.7–2.1) |
| Processor time per second of speech, 4 threads | 575 ms | 182 ms | 94 ms | 6.1 (5.8–6.5) | 1.9 (1.8–2.1) |
| Peak memory, 4 threads | 431 MB | 172 MB | 62 MB | 7.0 | 2.8 |
| Time to start | 4.54 s | 1.61 s | 0.09 s | 50 | 18 |

A GitHub runner, with two cores of an AMD EPYC 9V45 and 16 GB of memory, on Ubuntu 24.04
([log](https://github.com/tamerkanak/ema-bleeding/actions/runs/53166397116)):

|  | ema-lightning | ema-lightning-onnx | ema-bleeding | ratio to ema-lightning (95% interval) | ratio to ema-lightning-onnx (95% interval) |
| --- | --- | --- | --- | --- | --- |
| Speed, 1 thread | 13.4× real time | 23.6× real time | 35.6× real time | 2.7 (2.4–2.8) | 1.5 (1.5–1.5) |
| First sound, 1 thread | 92 ms | 66 ms | 47 ms | 2.1 (1.9–2.4) | 1.4 (1.4–1.4) |
| Processor time per second of speech, 1 thread | 78 ms | 43 ms | 28 ms | 2.7 (2.5–2.9) | 1.5 (1.5–1.5) |
| Peak memory, 1 thread | 666 MB | 196 MB | 45 MB | 14.8 | 4.3 |
| Speed, 2 threads | 18.1× real time | 40.0× real time | 64.2× real time | 3.5 (3.3–3.8) | 1.6 (1.6–1.6) |
| First sound, 2 threads | 67 ms | 43 ms | 28 ms | 2.5 (2.4–2.8) | 1.5 (1.5–1.6) |
| Processor time per second of speech, 2 threads | 109 ms | 46 ms | 31 ms | 3.5 (3.2–3.8) | 1.5 (1.4–1.5) |
| Peak memory, 2 threads | 629 MB | 197 MB | 51 MB | 12.4 | 3.9 |
| Speed, 4 threads | 16.6× real time | 42.5× real time | 64.7× real time | 3.9 (3.6–4.2) | 1.5 (1.5–1.6) |
| First sound, 4 threads | 88 ms | 44 ms | 28 ms | 3.3 (3.1–3.6) | 1.6 (1.6–1.6) |
| Processor time per second of speech, 4 threads | 111 ms | 75 ms | 57 ms | 1.9 (1.9–2.0) | 1.3 (1.3–1.3) |
| Peak memory, 4 threads | 637 MB | 198 MB | 54 MB | 11.7 | 3.6 |
| Time to start | 0.90 s | 0.32 s | 0.03 s | 30 | 10 |

The leads are smaller there, because PyTorch and ONNX Runtime make use of the newer processor's AVX-512 instructions. This
engine uses AVX2 on every x64 processor. GitHub does not let one choose the processor: three more runs, on an Intel Xeon
6975P-C, gave 2.8 to 4.3 times the speed of PyTorch and 1.7 to 1.9 times that of ONNX Runtime
([1](https://github.com/tamerkanak/ema-bleeding/actions/runs/53156287533), [2](https://github.com/tamerkanak/ema-bleeding/actions/runs/53156297653),
[3](https://github.com/tamerkanak/ema-bleeding/actions/runs/53156307271)).

- **The texts** are every twentieth sentence of
  [Freya-TR-Eval](https://huggingface.co/datasets/freyavoice/freya-tr-eval) (CC BY 4.0): 25 sentences, 75 seconds of
  speech, spoken with seed 0 at 48 kHz, in three rounds.
- **The engines** each run in a process of their own for each number of threads. They take turns sentence by sentence,
  so a computer that gets slower as it warms up does so for all of them. Their order changes, so that each is
  first, and comes right after each other one, about equally often: on the laptop, an engine can be a quarter slower right
  after another one.
- **The ONNX version** is the conversion [ozcancelik/ema-lightning-onnx](https://huggingface.co/ozcancelik/ema-lightning-onnx),
  run by [tools/onnx_port.py](../tools/onnx_port.py) with the same front end and the same cutting into parts as the
  original. It has the same weights in single precision. Its idle threads sleep, which is the fastest of three settings on
  the laptop. On the Xeon, one set of threads for all of its graphs was 5 to 7% faster
  ([log](https://github.com/tamerkanak/ema-bleeding/actions/runs/53156318955)). Its noise is its own, because only the time
  counts here.
- **Speed** is the length of the speech divided by the time from the written text to the last sample. Reading numbers and
  abbreviations out is part of that time.
- **First sound** is the time until a stream hands over its first part, which is one second long in all three engines.
  The table has the median.
- **Processor time** adds up all threads. PyTorch's threads keep a core busy while they wait for each other, so that is
  in it.
- **Peak memory** is the most that the process had in use since it started.
- **Time to start** runs from starting the process until it takes a text, the median of five starts. For the original
  that includes loading Python and PyTorch.
- **The intervals** hold the ratio with 95% confidence. They come from 5,000 bootstrap draws of the sentences.

Two things to know when you compare numbers. These sentences are short, three seconds on average, and each one comes after
a pause, as in a conversation. During a pause Windows puts cores to sleep, and the first sentence after it starts on
fewer of them. A long text runs faster: on the laptop, 13 seconds of speech at once come at 20× real time on one thread and
52× on four. And the original can do something that this engine cannot: speak many texts in one batch, above all on a GPU.
That was not measured here.

## Sound

All engines compute in single precision and round every sum, each in its own order. So all are compared with the exact
sound: what the original model computes in double precision. These are all 495 sentences of Freya-TR-Eval, 1,509 seconds,
as 16-bit samples. A step is the smallest difference that 16 bits can hold.

| | Equal samples | One step off | Further off | Largest error | Signal to noise: median | Worst 1% | Least |
|---|---|---|---|---|---|---|---|
| ema-bleeding | 98.75% | 1.20% | 0.053% | 136 steps | 76.8 dB | 72.6 dB | 53.4 dB |
| ema-lightning, four threads | 98.68% | 1.26% | 0.061% | 227 steps | 76.8 dB | 69.3 dB | 48.9 dB |
| ema-lightning, one thread | 98.64% | 1.29% | 0.071% | 227 steps | 76.7 dB | 69.4 dB | 48.9 dB |
| ema-lightning-onnx, four threads | 98.96% | 1.00% | 0.045% | 146 steps | 76.8 dB | 67.9 dB | 53.1 dB |
| The exact sound, in 16 bits | 100.00% | 0.00% | 0.000% | 0 steps | 77.0 dB | 74.6 dB | 73.9 dB |

The last row shows what storing a sample in 16 bits costs, without any other error. PyTorch has two rows because it
rounds differently on another number of threads. This engine gives the same bits on any. The ONNX version starts from the
same noise as the others here.

ema-bleeding is closer to the exact sound than ema-lightning on four threads in 278 of the 495 sentences,
and than the ONNX version in 202. The largest errors come from a few sentences in which the model is very sensitive:
there, the last digit of a sum is enough to change the sound measurably, in every engine. Compared directly with each other, 98.50% of the samples of ema-bleeding and
ema-lightning are equal, and 1.43% are one step apart.

## Text

All 495 sentences are read out the same way, and so are 4,971 of 5,000 made-up ones full of dates, prices, phone numbers,
units and abbreviations. The other 29 all hold an e-mail address in quotation marks. That is one of three cases that this
engine reads differently on purpose:

| Written | ema-lightning | ema-bleeding |
|---|---|---|
| `"info@example.com"` | tırnak i ne fe o et e iks a me pe le e nokta ce o me tırnak | "info et example nokta kom" |
| `telefon: 532 123 45 67.` | telefon: beş üç iki bir iki üç dört beş altmış yedi. | telefon: beş yüz otuz iki yüz yirmi üç kırk beş altmış yedi. |
| `günler`, with the dots of the ü as a character of their own, as macOS and PDF files often have it | gu nler | günler |

## Repeat it

Build the benchmark program, get the original, and run the two comparisons. They download the sentences, the ONNX
version, and the original weights if they are missing.

```sh
blood build ema_bench.main -o ema-bench
blood build ema_bleeding.main -o ema-bleeding
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
pip install ema-lightning==1.3.0 normalizer-tr==0.11.1 onnxruntime==1.32.0 psutil
python tools/benchmark.py ./ema-bench ema-lightning.safetensors --onnx --threads 1 4 --out result.json
python tools/compare.py ./ema-bleeding original/ema.pt original/decoder.pt --onnx
```

[CONTRIBUTING.md](../CONTRIBUTING.md) says how to get the files in `original`. The
[Benchmark workflow](../.github/workflows/benchmark.yml) runs the first comparison on a GitHub runner, in a fork too.
