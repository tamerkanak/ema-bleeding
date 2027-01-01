"""Measure ema-bleeding against the official PyTorch package on this machine, one request at a time.

    pip install ema-lightning==1.3.0 normalizer-tr==0.11.1 psutil
    blood build ema_bench.main -o ema-bench
    python tools/benchmark.py ./ema-bench ema-lightning.safetensors --threads 1 4 --out result.json

Each engine runs in a process of its own for each number of threads. They take turns sentence by sentence, so a
computer that slows down as it gets warm slows down all of them. Their order changes, because an engine can be slower
right after another one. The sentences are every twentieth one of Freya-TR-Eval (CC BY 4.0), spoken with seed 0 at
48 kHz. A time starts with the written text and ends with the last sample, so reading numbers and abbreviations out
is part of it; starting the program is not, and has a row of its own. Intervals are 95% bootstrap intervals over the
sentences.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import psutil

SENTENCES = ("freyavoice/freya-tr-eval", "freya_tr_eval.jsonl", "1c30761fce1b60997bb82fdf88b86dafefad0f72")
WARM_UP = ["Merhaba, nasılsınız?", "Bugün hava çok güzel, yarın da yağmur yağacakmış; toplantı öğleden sonra başlayacak."]
RATE = 48000


def serve(threads):
    """The official package behind the same questions and answers as `bench/main.blood`."""
    import torch
    torch.set_num_threads(threads)
    from ema_lightning import EMA
    tts = EMA("cpu")
    print("ready", os.getpid(), flush=True)
    for line in sys.stdin:
        what, text = line.rstrip("\n").split(" ", 1)
        began = time.perf_counter()
        if what == "first":
            stream = tts.stream(text, seed=0)
            samples = len(next(stream))
            stream.cancel()
        else:
            samples = len(tts.say(text, seed=0).audio)
        took = time.perf_counter() - began
        print(took if what == "first" else 0, took, samples, peak_memory(), flush=True)


def peak_memory():
    """The most memory this process has had in use, in bytes."""
    if os.name == "nt":
        return psutil.Process().memory_info().peak_wset
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


class Engine:
    """A process that answers requests, and what it has answered."""

    def __init__(self, name, threads, command):
        self.name, self.threads, self.whole, self.first, self.cpu, self.seconds = name, threads, {}, {}, {}, {}
        began = time.perf_counter()
        env = {**os.environ, "PYTHONUTF8": "1", "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8", env=env)
        ready = self.process.stdout.readline().split()
        if not ready:
            sys.exit(f"{name} did not start")
        self.start = time.perf_counter() - began
        # The Python of a virtual environment may be a small program that starts the real one.
        self.usage = psutil.Process(int(ready[1]) if len(ready) > 1 else self.process.pid)

    def busy(self):
        """Seconds of processor time the process has used, all threads together."""
        times = self.usage.cpu_times()
        return times.user + times.system

    def ask(self, what, text):
        before = self.busy()
        self.process.stdin.write(f"{what} {text}\n")
        self.process.stdin.flush()
        answer = self.process.stdout.readline().split()
        used = self.busy() - before
        # The next request waits until this process is at rest: PyTorch's threads spin for a moment after they are
        # done, and the official package finishes the part after the one that a caller stops at.
        seen = None
        while seen != (now := self.busy()):
            seen = now
            time.sleep(0.1)
        first, whole, samples, self.memory = map(float, answer)
        return first, whole, samples / RATE, used

    def measure(self, i, text):
        _, whole, self.seconds[i], cpu = self.ask("say", text)
        self.whole.setdefault(i, []).append(whole)
        self.cpu.setdefault(i, []).append(cpu)
        self.first.setdefault(i, []).append(self.ask("first", text)[0])

    def close(self):
        self.process.stdin.close()
        self.process.wait()


def sentences(step):
    from huggingface_hub import hf_hub_download
    repo, name, revision = SENTENCES
    with open(hf_hub_download(repo, name, repo_type="dataset", revision=revision), encoding="utf-8") as lines:
        return [json.loads(line)["text"] for line in lines][::step]


def in_turn(group, i, turn):
    """The engines in the order in which they speak sentence `i`. Each is first, and comes after each other one, as often
    as the others."""
    first = (i // 2 + turn) % len(group)
    group = group[::-1] if i % 2 else group
    return group[first:] + group[:first]


def column(engine, field):
    """One number per sentence: the median of the rounds."""
    return np.array([np.median(getattr(engine, field)[i]) for i in sorted(engine.seconds)])


def interval(statistic, *columns):
    """`statistic` of the columns, and its 95% bootstrap interval over the sentences."""
    rng, n = np.random.default_rng(0), len(columns[0])
    draws = [statistic(*(c[pick] for c in columns)) for pick in rng.integers(0, n, (5000, n))]
    return [float(x) for x in (statistic(*columns), *np.percentile(draws, [2.5, 97.5]))]


def report(official, ours, starts):
    def ratio(a, b):
        return a.sum() / b.sum()

    rows = [("", "ema-lightning", "ema-bleeding", "ratio (95% interval)")]
    for a, b in zip(official, ours, strict=True):
        long_a, long_b = (np.array([e.seconds[i] for i in sorted(e.seconds)]) for e in (a, b))
        with_threads = f"{a.threads} thread" + "s" * (a.threads > 1)
        times = [column(e, "whole") for e in (a, b)]
        low = interval(ratio, *times)
        rows.append((f"Speed, {with_threads}", f"{ratio(long_a, times[0]):.1f}× real time",
                     f"{ratio(long_b, times[1]):.1f}× real time", f"{low[0]:.1f} ({low[1]:.1f}–{low[2]:.1f})"))
        first = [column(e, "first") for e in (a, b)]
        low = interval(ratio, *first)
        rows.append((f"First sound, {with_threads}", f"{np.median(first[0]) * 1000:.0f} ms",
                     f"{np.median(first[1]) * 1000:.0f} ms", f"{low[0]:.1f} ({low[1]:.1f}–{low[2]:.1f})"))
        cpu = [np.array([np.mean(e.cpu[i]) for i in sorted(e.cpu)]) for e in (a, b)]
        low = interval(ratio, *cpu)
        rows.append((f"Processor time per second of speech, {with_threads}", f"{ratio(cpu[0], long_a) * 1000:.0f} ms",
                     f"{ratio(cpu[1], long_b) * 1000:.0f} ms", f"{low[0]:.1f} ({low[1]:.1f}–{low[2]:.1f})"))
        rows.append((f"Peak memory, {with_threads}", f"{a.memory / 2**20:.0f} MB", f"{b.memory / 2**20:.0f} MB",
                     f"{a.memory / b.memory:.1f}"))
    start = [np.median(s) for s in starts]
    rows.append(("Time to start", f"{start[0]:.2f} s", f"{start[1]:.2f} s", f"{start[0] / start[1]:.0f}"))
    rows.insert(1, ("---",) * 4)
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def machine():
    from importlib.metadata import version
    name = platform.processor()
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            name = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    elif sys.platform == "linux":
        with open("/proc/cpuinfo") as lines:
            name = next((line.split(":")[1].strip() for line in lines if line.startswith("model name")), name)
    return {"processor": name, "cores": psutil.cpu_count(logical=False), "threads": psutil.cpu_count(),
            "memory_gb": round(psutil.virtual_memory().total / 2**30), "system": platform.platform(),
            "python": platform.python_version(), "ema-lightning": version("ema-lightning"), "torch": version("torch")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("program", nargs="?", help="the built ema-bench")
    parser.add_argument("weights", nargs="?", help="ema-lightning.safetensors")
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--step", type=int, default=20, help="take every STEP-th sentence")
    parser.add_argument("--starts", type=int, default=5)
    parser.add_argument("--out", help="write every measurement to this JSON file")
    parser.add_argument("--serve", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.serve:
        return serve(args.serve)
    if not args.weights:
        parser.error("name the built ema-bench and the weight file")
    from huggingface_hub import hf_hub_download
    for name in ("config.json", "ema.pt", "decoder.pt"):
        hf_hub_download("canberkkkkkk/ema-lightning", name)
    texts = sentences(args.step)

    def official(threads):
        return Engine("ema-lightning", threads, [sys.executable, __file__, "--serve", str(threads)])

    def ours(threads):
        return Engine("ema-bleeding", threads, [os.path.abspath(args.program), os.path.abspath(args.weights), str(threads)])

    # The official package tries batch sizes the first time it speaks and keeps the best one for good.
    engine = official(args.threads[-1])
    engine.ask("say", WARM_UP[0])
    engine.close()
    starts = ([], [])
    for _ in range(args.starts):
        for make, into in zip((official, ours), starts, strict=True):
            engine = make(args.threads[-1])
            into.append(engine.start)
            engine.close()
    pairs = [(official(t), ours(t)) for t in args.threads]
    engines = [e for pair in pairs for e in pair]
    for text in WARM_UP:
        for engine in engines:
            engine.ask("say", text)
            engine.ask("first", text)
    for turn in range(args.rounds):
        for i, text in enumerate(texts):
            for pair in pairs:
                for engine in in_turn(pair, i, turn):
                    engine.measure(i, text)
            print(f"\rround {turn + 1} of {args.rounds}, sentence {i + 1} of {len(texts)}", end="", file=sys.stderr)
    print(file=sys.stderr)
    for engine in engines:
        engine.close()
    table = report(*zip(*pairs, strict=True), starts)
    about = machine()
    print(f"{about['processor']}, {about['cores']} cores, {about['memory_gb']} GB, {about['system']}; PyTorch {about['torch']}")
    print(f"{len(texts)} sentences, {sum(engines[0].seconds.values()):.0f} s of speech, {args.rounds} rounds\n\n{table}")
    if args.out:
        fields = ("name", "threads", "start", "memory", "seconds", "whole", "first", "cpu")
        with open(args.out, "w", encoding="utf-8") as file:
            json.dump({"machine": about, "sentences": texts, "starts": starts, "table": table,
                       "engines": [{f: getattr(e, f) for f in fields} for e in engines]}, file, ensure_ascii=False)


if __name__ == "__main__":
    main()
