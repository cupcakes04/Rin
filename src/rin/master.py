"""The Master: a handle on the store. It finds runs and answers queries; it does no model work."""

from __future__ import annotations

import shutil
import warnings
from pathlib import Path
from typing import Any

import duckdb

from rin.dataset import Dataset
from rin.run import Run
from rin.store import Layout, RunWriter
from rin.store.views import refresh


class Master:
    """Open (or create) a store:

        m = Master("workspace/store")
        m.sql("SELECT split, count(*) FROM media GROUP BY split").df()
    """

    def __init__(self, root: str | Path) -> None:
        self.layout = Layout(Path(root).resolve())
        self.layout.create()
        leftovers = sorted(p.name for p in self.layout.tmp.iterdir())
        if leftovers:
            # A run killed hard (out of memory, WSL2 crash) never cleans up; runs/ is still
            # complete, but these folders can be gigabytes.
            warnings.warn(
                f"{len(leftovers)} unfinished run folder(s) in {self.layout.tmp}: {leftovers[:5]}. "
                "If no run is in progress, delete them.",
                stacklevel=2,
            )
        self._con = duckdb.connect()  # in memory: the views point at the files, nothing is copied
        self._views_at: tuple[int, int] | None = None  # runs/'s (mtime, link count) when the views were built

    def __repr__(self) -> str:
        return f"Master({str(self.layout.root)!r})"

    def sql(self, query: str, params: list[Any] | None = None) -> duckdb.DuckDBPyRelation:
        """Run SQL over the store's tables (runs, media, frames, frame_sets, ...).

        Returns a DuckDB relation: print it, or call .df() for pandas, .fetchall() for tuples.
        """
        # A run enters and leaves runs/ by one rename, which changes the folder's mtime and, on ext4,
        # its link count (one per subfolder): rebuild the views only then (rebuilding on every call
        # cost 0.22 s at 1,390 runs, audit 2026-12-04 §2.5). The link count catches another process's
        # run within one clock tick of a coarse-mtime disk; this process's own writes and deletes
        # also clear the stamp directly.
        st = self.layout.runs.stat()
        stamp = (st.st_mtime_ns, st.st_nlink)
        if stamp != self._views_at:
            refresh(self._con, self.layout)
            self._views_at = stamp
        return self._con.sql(query, params=params)

    def run(self, run_id: str) -> Run:
        return Run(self, run_id)

    def delete(self, run: Run) -> None:
        """Remove a run from the store for good. Refused while another run takes it as input
        (delete that one first), and for a person's work (`human.*` runs), which no step can
        redo. The folder leaves `runs/` in one rename, so a crash can't leave half a run."""
        if not isinstance(run, Run):
            raise TypeError(f"delete takes a Run, got {run!r}")
        if run.step.startswith("human."):
            raise ValueError(f"{run.id} is a person's work ({run.step}); Rin doesn't delete it")
        users = [r for r, in self.sql("SELECT run_id FROM runs WHERE list_contains(inputs, ?)", [run.id]).fetchall()]
        if users:
            raise ValueError(f"{run.id} is an input of {len(users)} runs, e.g. {users[:3]}; delete those first")
        doomed = self.layout.tmp / f"deleting-{run.id}"
        self.layout.run_dir(run.id).rename(doomed)
        shutil.rmtree(doomed)
        self._forget_views()

    def _forget_views(self) -> None:
        self._views_at = None

    def runs(self) -> duckdb.DuckDBPyRelation:
        return self.sql("SELECT run_id, step, config, tags, inputs, who, finished_at FROM runs ORDER BY run_id")

    def dataset(
        self,
        *,
        labels: list[Run],
        frames: Run,
        top: int | None = None,
        gate: str,
        duplicate_iou: float | None = None,
    ) -> Dataset:
        """A training set, as a query: the first `top` frames of a ranked frame set (all of them
        when `top` is None), and the boxes of the `labels` runs on them that pass `gate`, an SQL
        condition on the instances columns plus `w`, `h`, `area` (e.g. "score >= 0.5"). With
        `duplicate_iou`, of two boxes on one frame overlapping that much, the lower-scored one
        is dropped. Every frame must have been labelled by exactly one of the `labels` runs.
        Writes nothing; `export.yolo` freezes it into a run."""
        return Dataset(self, labels=labels, frames=frames, top=top, gate=gate, duplicate_iou=duplicate_iou)

    def writer(self, **kwargs: Any) -> RunWriter:
        """A RunWriter on this store. Steps use it; notebooks don't need it."""
        return RunWriter(self.layout, on_saved=self._forget_views, **kwargs)
