"""Draw docs/demo.gif: the benchmark once more, at its real speed.

    pip install numpy pillow
    python tools/demo.py ./ema-bleeding result.json --out docs/demo.gif

result.json is what tools/benchmark.py writes with --out. Every engine draws on a strip of its own, on which a small
square is a second of speech. A sentence appears at the moment at which the engine had it ready in the benchmark. The
waves are the speech itself, as ema-bleeding makes it.
"""
import argparse
import json
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

RATE = 48000
PAPER, FINE, COARSE = "#FFF8F5", "#FBE5DF", "#F4C6BE"
INK, MUTED, GREY, RED = "#2A1A1C", "#7A6668", "#8A7F80", "#B9101F"
WIDTH, LEFT, SQUARE = 1200, 68, 14
RIGHT = WIDTH - LEFT
# Where the lanes begin, the room for the text above a strip, and the room below it.
LANES, LABEL, GAP = 186, 52, 30
# Shapes are drawn this much larger and then reduced, which makes their edges smooth.
SMOOTH = 4
MADE_WITH = {"ema-bleeding": "written in Blood", "ema-lightning": "PyTorch", "ema-lightning-onnx": "ONNX Runtime"}


class Lane:
    """An engine: when each of its sentences was ready, and what else is known about it."""

    def __init__(self, engine, start, top, height):
        order = sorted(engine["whole"], key=int)
        self.ready = np.cumsum([np.median(engine["whole"][i]) for i in order])
        self.name, self.top, self.height = engine["name"], top, height
        self.ours = self.name == "ema-bleeding"
        self.facts = f"{engine['memory'] / 2**20:.0f} MB of memory, starts in {start:.{2 if start < 1 else 1}f} s"

    @property
    def end(self):
        return self.ready[-1]


class Pen:
    """Writes and paints on an image."""

    def __init__(self, face):
        self.face, self.fonts = face, {}

    def font(self, size, weight):
        if (size, weight) not in self.fonts:
            font = self.fonts[size, weight] = ImageFont.truetype(self.face, size)
            font.set_variation_by_axes([weight, 100])
        return self.fonts[size, weight]

    def write(self, image, x, y, text, size, weight=400, colour=INK, anchor="ls", strength=1.0):
        """Writes `text` from, around or up to `x` on the line `y`, and returns where it ends."""
        font = self.font(size, weight)
        left, top, right, bottom = font.getbbox(text, anchor=anchor)
        mask = Image.new("L", (right - left + 2, bottom - top + 2))
        ImageDraw.Draw(mask).text((1 - left, 1 - top), text, 255, font, anchor)
        stamp(image, mask, x + left - 1, y + top - 1, colour, strength)
        return x + right

    def clock(self, image, x, y, seconds):
        """A time that ends at `x`. Every digit has the same room, so that nothing trembles."""
        self.write(image, x, y, "s", 36, 600, anchor="rs")
        x -= 30
        for sign in reversed(f"{seconds:.1f}"):
            room = 16 if sign == "." else 33
            self.write(image, x - room / 2, y, sign, 60, 700, anchor="ms")
            x -= room


def stamp(image, mask, x, y, colour, strength=1.0):
    if strength < 1:
        mask = mask.point(lambda v: round(v * strength))
    image.paste(colour, (round(x), round(y)), mask)


def wave(samples, height):
    """A sound as a mask, SQUARE pixels for a second."""
    columns = int(len(samples) / RATE * SQUARE * SMOOTH)
    starts = np.linspace(0, len(samples), columns, endpoint=False).astype(int)
    half, line = height * SMOOTH / 2, 0.8 * SMOOTH
    high, low = np.maximum.reduceat(samples, starts), np.minimum.reduceat(samples, starts)
    # The few loudest peaks are cut, or the rest would look faint.
    scale = 0.96 * half / np.percentile(high, 98)
    high, low = np.minimum(high * scale, 0.96 * half), np.maximum(low * scale, -0.96 * half)
    y = half - 0.5 - np.arange(height * SMOOTH)[:, None]
    return Image.fromarray(((y <= high + line) & (y >= low - line)).astype(np.uint8) * 255).reduce(SMOOTH)


def drop(width, height):
    """A drop as a mask."""
    t = np.linspace(0, 2 * np.pi, 120)
    x, y = np.sin(t) * np.sin(t / 2) ** 1.7, -np.cos(t)
    points = np.stack([(x / np.abs(x).max() + 1) / 2 * width, (y + 1) / 2 * height], 1) * SMOOTH
    mask = Image.new("L", (round(width) * SMOOTH, round(height) * SMOOTH))
    ImageDraw.Draw(mask).polygon([tuple(p) for p in points], 255)
    return mask.reduce(SMOOTH)


def circle(size, x, y, radius, line=0):
    """A disc around a point, or a ring if `line` is its width, as a mask for a whole picture."""
    mask = Image.new("L", (size[0] * SMOOTH, size[1] * SMOOTH))
    box = [SMOOTH * v for v in (x - radius, y - radius, x + radius, y + radius)]
    ImageDraw.Draw(mask).ellipse(box, 0 if line else 255, 255, max(1, line * SMOOTH))
    return mask.reduce(SMOOTH)


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


class Chart:
    DROP = (LEFT + 18, 68)

    def __init__(self, pen, lanes, sounds, note):
        self.pen, self.lanes, self.note = pen, lanes, note
        self.wave = wave(np.concatenate(sounds), lanes[0].height)
        self.bounds = np.rint(np.cumsum([0] + [len(s) for s in sounds]) / RATE * SQUARE).astype(int)
        self.seconds = self.bounds[-1] / SQUARE
        self.end = max(lane.end for lane in lanes)
        self.size = (WIDTH, lanes[-1].top + lanes[-1].height + 62)
        self.empty = self.background()

    def background(self):
        image = Image.new("RGB", self.size, PAPER)
        draw, write = ImageDraw.Draw(image), self.pen.write
        x = write(image, LEFT + 54, 86, "EMA Lightning, rewritten in ", 54, 700)
        write(image, x, 86, "Blood", 54, 700, RED)
        for lane in self.lanes:
            for colour, step in ((FINE, 1), (COARSE, 5)):
                for i in range(0, (RIGHT - LEFT) // SQUARE + 1, step):
                    draw.line([(LEFT + i * SQUARE, lane.top), (LEFT + i * SQUARE, lane.top + lane.height)], colour)
                for i in range(0, lane.height // SQUARE + 1, step):
                    draw.line([(LEFT, lane.top + i * SQUARE), (RIGHT, lane.top + i * SQUARE)], colour)
            # The same model twice: what it runs on tells its lanes apart.
            x = write(image, LEFT, lane.top - 15, lane.name.removesuffix("-onnx"), 34, 600)
            write(image, x + 12, lane.top - 15, MADE_WITH[lane.name], 29, 400, MUTED)
        write(image, LEFT, self.size[1] - 24, self.note, 24, 400, MUTED)
        return image

    def draw(self, t, size=1.0, question=1.0, answer=0.0, drop_at=None, drop_size=1.0):
        """The chart `t` seconds after the start. `size` shrinks the waves, and `question` and `answer` tell how strongly
        each of the two lines that share the place under the title shows."""
        image, pen = self.empty.copy(), self.pen
        pen.write(image, LEFT + 54, 132, f"Time to make {self.seconds:.0f} seconds of Turkish speech", 34, 400, MUTED,
                  strength=question)
        pen.write(image, LEFT + 54, 132, self.answer(), 34, 700, strength=answer)
        for lane in self.lanes:
            for i, ready in enumerate(lane.ready):
                grown = size * ease((t - ready) / 0.2)
                if grown > 0:
                    left, right = self.bounds[i], self.bounds[i + 1]
                    part = self.wave.crop((left, 0, right, lane.height))
                    height = max(2, 2 * round(lane.height * grown / 2))
                    if height != lane.height:
                        part = part.resize((right - left, height), Image.Resampling.BOX)
                    stamp(image, part, LEFT + left, lane.top + (lane.height - height) // 2, RED if lane.ours else GREY)
            pen.clock(image, RIGHT, lane.top - 15, min(max(t, 0), lane.end) if size == 1 else 0)
            pen.write(image, RIGHT - 190, lane.top - 15, lane.facts, 27, 400, MUTED, "rs",
                      size * ease((t - lane.end - 0.4) / 0.3))
        x, y = drop_at or self.DROP
        if drop_size > 0.1:
            stamp(image, drop(36 * drop_size, 50 * drop_size), x - 18 * drop_size, y - 25 * drop_size, RED)
        return image

    def answer(self):
        ours = next(lane.end for lane in self.lanes if lane.ours)
        others = [f"{lane.end / ours:.1f}".removesuffix(".0") + f"× faster than {MADE_WITH[lane.name]}"
                  for lane in self.lanes[::-1] if not lane.ours]
        return ", ".join(others) + "." + " Same weights, same sound." * (len(others) == 1)


def last_page(pen, size, strength):
    image = Image.new("RGB", size, RED)
    middle, y = size[0] // 2, size[1] // 2
    stamp(image, drop(70, 97), middle - 35, y - 222, PAPER, strength)
    pen.write(image, middle, y + 6, "EMA Bleeding", 118, 700, PAPER, "ms", strength)
    pen.write(image, middle, y + 72, "Turkish text to speech, written in Blood", 42, 400, PAPER, "ms", strength)
    pen.write(image, middle, y + 146, "github.com/tamerkanak/ema-bleeding", 38, 600, PAPER, "ms", strength)
    pen.write(image, middle, size[1] - 34, "Model and voice: EMA Lightning by Canberk Aslan", 27, 400, PAPER, "ms", strength)
    return image


def play(chart):
    """All pictures, each with the seconds for which it stays."""
    end, lane = chart.end, next(lane for lane in chart.lanes if lane.ours)
    full = chart.draw(end + 9, question=0, answer=1)
    yield full, 1.6
    for k in range(1, 7):
        yield chart.draw(end + 9, size=1 - k / 6, question=0, answer=1 - k / 6), 0.05
    for k in range(1, 5):
        yield chart.draw(-1, question=k / 4), 0.05
    yield chart.draw(-1), 0.7
    (x, high), low = chart.DROP, lane.top + lane.height / 2 - 20
    for k in range(1, 10):
        yield chart.draw(-1, drop_at=(x, high + (low - high) * (k / 9) ** 2)), 0.04
    for step in range(int((end + 0.9) / 0.05) + 1):
        t = step * 0.05
        question, answer = 1 - ease((t - end - 0.3) / 0.2), ease((t - end - 0.5) / 0.3)
        image = chart.draw(t, question=question, answer=answer, drop_size=ease((t - 0.5) / 0.8))
        if t == 0:
            stamp(image, drop(60, 24), x - 30, low + 8, RED)
        elif t < 0.35:
            stamp(image, circle(chart.size, x, low + 20, 76 * ease(t / 0.35), 5), 0, 0, RED, 1 - t / 0.35)
        yield image, 0.05
    yield full, 2.8
    for k in range(1, 11):
        image = full.copy()
        stamp(image, circle(chart.size, x, high, 1300 * (k / 10) ** 2 + 20), 0, 0, RED)
        yield image, 0.04
    for k in range(5):
        yield last_page(chart.pen, chart.size, k / 4), 0.05 if k < 4 else 2.6


def colours(chart):
    """The colours that all pictures share, taken from a few of them."""
    few = [chart.draw(chart.end + 9, 1, 0, 1), chart.draw(chart.end + 9, 0.5, 0.5, 0.5), chart.draw(-1),
           last_page(chart.pen, chart.size, 1), last_page(chart.pen, chart.size, 0.5)]
    sheet = Image.new("RGB", (chart.size[0], chart.size[1] * len(few)))
    for i, picture in enumerate(few):
        sheet.paste(picture, (0, i * chart.size[1]))
    return sheet.quantize(96, Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("program", help="the built ema-bleeding, with the weights next to it")
    parser.add_argument("result", help="what tools/benchmark.py wrote with --out")
    parser.add_argument("--out", default="docs/demo.gif")
    parser.add_argument("--font", default="C:/Windows/Fonts/bahnschrift.ttf", help="a variable font with weight and width")
    args = parser.parse_args()
    with open(args.result, encoding="utf-8") as file:
        result = json.load(file)
    threads = max(e["threads"] for e in result["engines"])
    engines = [e for e in result["engines"] if e["threads"] == threads]
    names = dict.fromkeys(e["name"] for e in result["engines"])
    starts = dict(zip(names, map(np.median, result["starts"]), strict=True))
    engines.sort(key=lambda e: sum(np.median(times) for times in e["whole"].values()))
    height = SQUARE * (8 if len(engines) < 3 else 6)
    lanes = [Lane(engine, starts[engine["name"]], LANES + LABEL + i * (height + LABEL + GAP), height)
             for i, engine in enumerate(engines)]
    sounds = []
    for i, text in enumerate(result["sentences"]):
        spoken = subprocess.run([args.program, "--raw", "-q", "--seed", "0", text], stdout=subprocess.PIPE, check=True)
        sounds.append(np.frombuffer(spoken.stdout, "<i2").astype(np.float64))
        if abs(len(sounds[-1]) / RATE - engines[0]["seconds"][str(i)]) > 0.001:
            parser.error(f"this program does not make the speech that was measured: {text}")
    machine = result["machine"]
    processor = machine["processor"].split(" CPU")[0].replace("(R)", "").replace("(TM)", "")
    note = f"The benchmark, replayed at real speed: {len(sounds)} sentences on {threads} threads of an {processor}."
    chart = Chart(Pen(args.font), lanes, sounds, note)
    shared, pictures, times = colours(chart), [], []
    for picture, seconds in play(chart):
        pictures.append(picture.quantize(palette=shared, dither=Image.Dither.NONE))
        times.append(round(seconds * 1000))
    pictures[0].save(args.out, save_all=True, append_images=pictures[1:], duration=times, loop=0)
    print(f"{args.out}: {len(pictures)} pictures, {sum(times) / 1000:.1f} s, {chart.size[0]}×{chart.size[1]}")


if __name__ == "__main__":
    main()
