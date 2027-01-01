"""The official ema-lightning package, loaded from its two checkpoints: as it is, and in double precision.

Single precision rounds every sum, and how much that changes the sound depends on the order of the sums. The same
model in double precision rounds half a billion times more finely, so its result can stand for the exact one, and the
rounding errors of both engines can be measured against it. What the original code always makes in single precision,
such as the noise and the tables of positions, stays as it is.
"""
import os
import platform

if platform.machine().lower() in ("amd64", "x86_64"):
    # PyTorch's noise for a seed differs in the last digit between processors. This engine follows its AVX2 code.
    os.environ.setdefault("ATEN_CPU_CAPABILITY", "avx2")

from ema_lightning.api import EMA  # noqa: E402
from ema_lightning.decoder import load_decoder  # noqa: E402
from ema_lightning.engine import Engine  # noqa: E402
from ema_lightning.frontend import Frontend  # noqa: E402
from ema_lightning.model import load_acoustic  # noqa: E402


class Exact(Engine):
    """The package's engine in double precision, starting from the same single-precision noise."""

    def __init__(self, ema, decoder):
        super().__init__(load_acoustic(ema, "cpu").double(), load_decoder(decoder, "cpu").double(), "cpu")
        self.model.t_embed.register_forward_pre_hook(lambda _module, args: (args[0].double(),))

    def noise(self, piece):
        return super().noise(piece).double()


def official(ema, decoder):
    """The package as anyone uses it."""
    model = load_acoustic(ema, "cpu")
    return EMA._from_parts(model, load_decoder(decoder, "cpu"), Frontend(model.vocab), "cpu")
