"""Where things are on disk. The only module that knows the store's folder names."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Layout:
    root: Path
    """The store folder, e.g. workspace/store. Its parent is the workspace."""

    @property
    def workspace(self) -> Path:
        """Media paths are stored relative to this folder, so store and media move together."""
        return self.root.parent

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def tmp(self) -> Path:
        """Runs being written. On the same disk as runs/, so the final rename is one step."""
        return self.root / "tmp"

    @property
    def frames(self) -> Path:
        """The frame cache (D-29): decoded frames as JPEGs. Derived data, safe to delete."""
        return self.root / "frames"

    @property
    def clips(self) -> Path:
        """Short clips around a frame, for a person to see motion (a check page). Derived data, safe to delete."""
        return self.root / "clips"

    @property
    def checks(self) -> Path:
        """Checks in progress (D-16): what each check page shows, and the person's answers so far.
        The answers are a person's work until `human.annotate` files them: never delete them."""
        return self.root / "checks"

    def run_dir(self, run_id: str) -> Path:
        return self.runs / run_id

    def frame_file(self, media_id: str, frame_idx: int) -> Path:
        return self.frames / media_id / f"{frame_idx}.jpg"

    def clip_file(self, media_id: str, frame_idx: int, seconds: float) -> Path:
        return self.clips / media_id / f"{frame_idx}_pm{seconds:g}s.mp4"

    def media_file(self, relative_path: str) -> Path:
        """A media path as stored in the media table, back to a file on disk."""
        return self.workspace / relative_path

    def create(self) -> None:
        for folder in (self.runs, self.tmp):
            folder.mkdir(parents=True, exist_ok=True)

    def relative_media_path(self, path: Path) -> str:
        """Path of a media file relative to the workspace; refuses files outside it."""
        resolved = path.resolve()
        try:
            return resolved.relative_to(self.workspace).as_posix()
        except ValueError:
            raise ValueError(
                f"{resolved} is outside the workspace {self.workspace}. "
                "Put media under the workspace (e.g. workspace/media/) so the store can find it."
            ) from None
