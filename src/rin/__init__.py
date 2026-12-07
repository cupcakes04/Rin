"""Rin: raw video in, curated and checked labels out, small student models trained on them.

    from rin import Master, core, curate
    m = Master("workspace/store")
"""

from rin import check, core, curate, evaluate, export, human, truth
from rin.master import Master
from rin.run import Run

__all__ = ["Master", "Run", "check", "core", "curate", "evaluate", "export", "human", "truth"]
