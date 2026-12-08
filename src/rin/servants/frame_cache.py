"""The frame cache (D-29): the frames a servant needs, decoded once into JPEGs in the store.

Servants read these files and never decode video, so every model sees the same pixels and no
model environment needs a video decoder. Derived data: delete `store/frames/` and it rebuilds.
Each JPEG is pushed to disk before it is renamed into place, so a crash never leaves an empty one.
Beside it, `cache_clips`: short H.264 clips around a frame in `store/clips/`, for a person to see
motion in the viewer; no model reads them.
"""

from __future__ import annotations

import os
import time
import warnings
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from PIL import Image

from rin.master import Master
from rin.media import Rgb, read_frames
from rin.run import Run
from rin.store import write_durably

JPEG_QUALITY = 95
"""A second lossy compression on top of H.264 (D-29's known cost); 95 keeps that loss small."""


def cached_frames(m: Master, frames: Run) -> list[tuple[str, int, Path]]:
    """(media_id, frame_idx, JPEG path) for every frame of a frame set, ordered by media_id and
    frame_idx. Frames not cached yet are decoded first: one pass per media, at full size."""
    if "frame_sets" not in frames.tables:
        raise TypeError(f"Caching frames needs a frame set; {frames.id} wrote {frames.tables}")
    keys = m.sql("SELECT media_id, frame_idx FROM frame_sets WHERE run_id = ?", [frames.id]).fetchall()
    return cache_frames(m, keys)


def cache_frames(m: Master, keys: list[tuple[str, int]]) -> list[tuple[str, int, Path]]:
    """`cached_frames` for a list of (media_id, frame_idx) that isn't a whole frame set."""
    by_media: dict[str, set[int]] = {}
    for media_id, idx in keys:
        by_media.setdefault(media_id, set()).add(int(idx))
    paths = dict(m.sql("SELECT media_id, path FROM media WHERE list_contains(?, media_id)", [list(by_media)]).fetchall())
    unknown = sorted(set(by_media) - set(paths))
    if unknown:
        raise KeyError(f"No media {unknown[:3]} in the store")
    per_media = [(media_id, paths[media_id], sorted(by_media[media_id])) for media_id in sorted(by_media)]

    out: list[tuple[str, int, Path]] = []
    for media_id, path, idx in per_media:
        files = [m.layout.frame_file(media_id, i) for i in idx]
        # An empty file is a frame a crash cut off before older Rin pushed it to disk: decode it again.
        missing = [i for i, f in zip(idx, files, strict=True) if not f.exists() or f.stat().st_size == 0]
        if missing:
            started = time.perf_counter()
            files[0].parent.mkdir(parents=True, exist_ok=True)
            for i, rgb in read_frames(m.layout.media_file(path), missing):
                _write_jpeg(m.layout.frame_file(media_id, i), rgb)
            print(f"cached {len(missing)} frames of {path} in {time.perf_counter() - started:.1f} s")
        out += [(media_id, i, f) for i, f in zip(idx, files, strict=True)]

    stray = sorted(str(p) for media_id, _, _ in per_media for p in (m.layout.frames / media_id).glob("*.partial"))
    if stray:
        # Left by a process that died mid-write; a cache in use by another process has them too.
        warnings.warn(
            f"{len(stray)} unfinished frame file(s) in the cache, e.g. {stray[:3]}. "
            "If no other process is caching frames, delete them.",
            stacklevel=2,
        )
    return out


def cache_clips(m: Master, keys: list[tuple[str, int]], seconds: float) -> list[tuple[str, int, Path]]:
    """(media_id, frame_idx, MP4 path) for a clip around each frame: every frame of the media
    from `seconds` before it to `seconds` after (cut short at the media's ends), at the media's
    own rate, H.264. For a person to see motion beside a still (the viewer), not for models.
    One decoding pass per media; clips already cached are reused."""
    if not isinstance(seconds, (int, float)) or isinstance(seconds, bool) or not 0 < seconds <= 30:
        raise ValueError(f"seconds must be in (0, 30], got {seconds!r}")
    by_media: dict[str, set[int]] = {}
    for media_id, idx in keys:
        by_media.setdefault(media_id, set()).add(int(idx))
    paths = dict(m.sql("SELECT media_id, path FROM media WHERE list_contains(?, media_id)", [list(by_media)]).fetchall())
    unknown = sorted(set(by_media) - set(paths))
    if unknown:
        raise KeyError(f"No media {unknown[:3]} in the store")

    out: list[tuple[str, int, Path]] = []
    for media_id in sorted(by_media):
        centres = sorted(by_media[media_id])
        # An empty file is a clip a crash cut off: encode it again (as cache_frames does).
        todo = [c for c in centres if not (f := m.layout.clip_file(media_id, c, seconds)).exists() or f.stat().st_size == 0]
        if todo:
            started = time.perf_counter()
            _write_clips(m, media_id, paths[media_id], todo, seconds)
            print(f"cut {len(todo)} clips of ±{seconds:g} s from {paths[media_id]} in {time.perf_counter() - started:.1f} s")
        out += [(media_id, c, m.layout.clip_file(media_id, c, seconds)) for c in centres]
    return out


def _write_clips(m: Master, media_id: str, path: str, centres: list[int], seconds: float) -> None:
    """Every clip of one media in one decoding pass: a frame goes to each clip whose window holds it."""
    pts = dict(m.sql("SELECT frame_idx, pts FROM frames WHERE media_id = ?", [media_id]).fetchall())
    missing = [c for c in centres if c not in pts]
    if missing:
        raise KeyError(f"{media_id} has no frame {missing[:3]}")
    if len(pts) < 2:
        raise ValueError(f"{media_id} has {len(pts)} frame(s): an image has no clip")
    ordered = sorted(pts)
    steps = sorted(pts[b] - pts[a] for a, b in zip(ordered, ordered[1:]))
    rate = Fraction(1 / steps[len(steps) // 2]).limit_denominator(1001)  # the media's own rate
    windows = {c: [i for i in ordered if abs(pts[i] - pts[c]) <= seconds] for c in centres}
    wanted = sorted({i for frames in windows.values() for i in frames})
    targets = {c: m.layout.clip_file(media_id, c, seconds) for c in centres}
    targets[centres[0]].parent.mkdir(parents=True, exist_ok=True)
    partials = {c: t.with_name(f"{t.name}.{os.getpid()}.partial.mp4") for c, t in targets.items()}
    open_: dict[int, tuple[av.container.OutputContainer, av.video.stream.VideoStream]] = {}
    try:
        for i, rgb in read_frames(m.layout.media_file(path), wanted):
            for c, frames in windows.items():
                if i == frames[0]:
                    container = av.open(str(partials[c]), mode="w")
                    stream = container.add_stream("libx264", rate=rate)
                    stream.width, stream.height = rgb.shape[1] - rgb.shape[1] % 2, rgb.shape[0] - rgb.shape[0] % 2
                    stream.pix_fmt = "yuv420p"  # what browsers play
                    open_[c] = (container, stream)
                if c in open_ and frames[0] <= i <= frames[-1]:
                    container, stream = open_[c]
                    even = np.ascontiguousarray(rgb[: stream.height, : stream.width])
                    for packet in stream.encode(av.VideoFrame.from_ndarray(even, format="rgb24")):
                        container.mux(packet)
                if c in open_ and i == frames[-1]:
                    container, stream = open_.pop(c)
                    for packet in stream.encode():
                        container.mux(packet)
                    container.close()
                    write_durably(targets[c], lambda p, src=partials[c]: os.replace(src, p))
    finally:
        for container, _ in open_.values():
            container.close()
        for p in partials.values():
            p.unlink(missing_ok=True)


def _write_jpeg(target: Path, rgb: Rgb) -> None:
    write_durably(target, lambda partial: Image.fromarray(rgb).save(partial, format="JPEG", quality=JPEG_QUALITY))
