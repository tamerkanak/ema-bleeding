# Contributing

Bug reports are welcome, and so are changes. For a text that is read out wrongly, please give the text, what
`ema-bleeding --normalize` prints for it, and what you expected. If the
[original package](https://github.com/canberk7/ema-lightning) reads it the same way, the rule comes from
[normalizer-tr](https://github.com/erdemtuna/normalizer-tr), and that is the better place to report it.

## Checks

The code builds with the version of Blood that [workspace.blood](workspace.blood) names.

```sh
blood check
blood lint
blood test --release
```

Tests that need the weights are skipped without them. They compare every step of the engine with what the original
package computes. To run them, make the weight file and a reference with Python 3.11 or newer:

```sh
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
pip install ema-lightning==1.3.0 normalizer-tr==0.11.1 safetensors psutil
hf download canberkkkkkk/ema-lightning ema.pt decoder.pt --revision 1ff3873991abec587ec6fc68e95df4e72b9d297a --local-dir original
python tools/convert.py original/ema.pt original/decoder.pt ema-lightning.safetensors
python tools/reference.py original/ema.pt original/decoder.pt reference.safetensors \
    "Merhaba, nasılsınız?" "Bugün hava çok güzel, yarın da yağmur yağacakmış; toplantı öğleden sonra başlayacak."
EMA_WEIGHTS=$PWD/ema-lightning.safetensors EMA_REFERENCE=$PWD/reference.safetensors blood test --release
```

`tools/compare.py` compares whole sentences, as text and as sound, and `tools/benchmark.py` compares speed and memory.
Please run the first after a change to the arithmetic or the reading rules, and both after one that is meant to make
something faster.

## Style

- A commit does one thing, and its message says why.
- Files in `ema/kernel` that were tuned by hand name the plain version that a test compares them with.
- The engine has no dependencies besides Blood's own library. Please keep it that way.
