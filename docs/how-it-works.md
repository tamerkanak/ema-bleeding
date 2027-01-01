# How it works

A text takes six steps to become sound. The shares are of one thread's time for 13 seconds of speech.

| Step | What it does | Time | Source |
|---|---|---|---|
| Reading out | Writes numbers, dates, prices, abbreviations and foreign names as Turkish words, and cuts long texts at sentence ends | 0.1% | [ema/text](../ema/text) |
| Text features | Four ConvNeXt blocks turn letters into one row of features each | 0.8% | [text.blood](../ema/acoustic/text.blood) |
| Durations | Two convolutions tell how long each letter lasts, at 25 frames a second | 0.4% | [text.blood](../ema/acoustic/text.blood) |
| Aligner | Every frame attends to the letters of its own word and of the two next to it | 0.3% | [aligner.blood](../ema/acoustic/aligner.blood) |
| Sampler | A transformer of six blocks turns noise into 64 numbers per frame, in four steps | 25% | [sampler.blood](../ema/acoustic/sampler.blood) |
| Decoder | Six stages of convolutions raise 25 frames a second to 48,000 samples | 73% | [ema/decoder](../ema/decoder) |

The architecture is that of [EMA Lightning](https://github.com/canberk7/ema-lightning). What is new here is how the
arithmetic is done.

## Where the speed comes from

**Fewer multiplications.** Nearly all of the decoder's work is convolutions with three, five and nine taps, where each
tap is a matrix. Four neighbouring outputs of such a filter are coefficients of a product of two polynomials, so they
can be worked out from the product's values at a few points: the method of Toom and Cook, which image models know as
Winograd convolution. For four outputs, three taps need 6 matrix products instead of 12, five taps 8 instead of 20, and
nine taps 16 instead of 36. Getting to the points and back takes sums that cost little
([toom.blood](../ema/kernel/toom.blood)).

**Data that stays in the cache.** PyTorch runs one layer over a window of four seconds, writes the result to memory, and
then runs the next. At up to 48,000 rows a second those results do not fit in the cache. Here a few rows at a time go
through all six stages, and every layer keeps only the rows that later ones will still look at
([unit.blood](../ema/decoder/unit.blood)). This is also why a thread needs less than three megabytes of its own.

**Threads that rarely meet.** When each layer is divided among the threads, they have to wait for each other after every
layer. Here each thread decodes a stretch of time of its own, from the first layer to the last, and they meet once at the
end. Since a layer looks at neighbouring rows, a stretch starts a little earlier than its first sample, by as many rows
as the layers look back. Every layer also groups its rows the same way wherever a stretch starts. So there are no
seams: a sample is the same to the last bit, whichever thread makes it.

**Kernels for known shapes.** The matrix product handles six rows and sixteen columns at a time, which fills the sixteen
vector registers of an x64 processor ([gemm.blood](../ema/kernel/gemm.blood)). The decoder's few matrix sizes are written
out, so the compiler knows every position in advance and leaves the bounds checks out. All of it is ordinary Blood with
its checks on; there is no C and no assembly.

**No tiny numbers.** Attention over padding leads to numbers so small that processors need a hundred times longer for
them. The softmax stops short of those ([rows.blood](../ema/kernel/rows.blood)).

## What was not worth it

- More threads than cores. Eight threads on four cores are a fifth faster, but take almost half as much processor time
  again: two threads on one core share its multipliers, and those are what the work waits for. So the default is half of
  the logical processors.
- Threads that take work over from slower ones. Starting a stretch costs as much as decoding two frames, and that was
  more than the shorter wait at the end gained.
- A transform that takes still fewer products for nine taps. It was faster in two of the six stages only, and its kernels
  took 8 MB more.

Half-precision and 8-bit weights were not tried, since the goal was the original sound.

## How exact it is

Single-precision sums depend on their order: `(a + b) + c` and `a + (b + c)` can differ in the last of 24 bits. So two
programs that add the same numbers up differently do not get equal samples, and neither does PyTorch on another number of
threads. What counts is how far a result is from the exact one. In double precision the original model rounds half a
billion times more finely, so its result can stand for that. The [parity tests](../ema/parity_tests.blood) hold every step to it, and
[the benchmarks](benchmarks.md#sound) show how close whole sentences come, in this engine and in PyTorch.

Long sums lose the most, so the kernels add up 64 products at a time and then the parts
([gemm.blood](../ema/kernel/gemm.blood)). That halves the error and costs one percent of the time.

Here the order of the sums is the same on every computer and on any number of threads. So are the samples, to the last
bit, whether a text is made at once or part by part. A test holds them to a checksum.

The random numbers come from the same generator as PyTorch's and are equal to them bit for bit on a processor with AVX2
([noise.blood](../ema/noise.blood)), because other noise would be another reading of the sentence. With AVX-512, PyTorch
itself rounds some of them differently.
