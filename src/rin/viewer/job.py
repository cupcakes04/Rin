"""FiftyOne side of the viewer (D-16). Runs in this folder's own environment; imports nothing from Rin.

    uv run --project src/rin/viewer python job.py <spec.json>

spec["command"] is one of:
- "load": build a throwaway FiftyOne dataset `name` from frames (cached JPEGs), each frame's
  boxes from runs (and marks) and lines as read-only fields, its tags, and a field a person
  draws into (empty, or holding a run's boxes to start from). Frames with a clip become groups
  of two slices: "frame" (the still, the default) and "clip" (the video around it).
- "dump": write the boxes drawn in `field` of dataset `name`, and each frame's tags and last
  change, to `out`.

The App itself is started by hand while the person draws:
    uv run --project src/rin/viewer fiftyone app launch <name>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import fiftyone as fo


def load(spec: dict) -> None:
    name = spec["name"]
    if fo.dataset_exists(name):
        if not spec["replace"]:
            raise SystemExit(f"A FiftyOne dataset {name!r} exists; pass replace=True to rebuild it")
        fo.delete_dataset(name)
    dataset = fo.Dataset(name, persistent=True)  # persistent: survives restarting the App
    grouped = any(frame["clip"] for frame in spec["frames"])
    if grouped and not all(frame["clip"] for frame in spec["frames"]):
        raise SystemExit("Either every frame has a clip or none does")
    if grouped:
        dataset.add_group_field("group", default="frame")
    samples = []
    for frame in spec["frames"]:
        found = {"rin_media_id": frame["media_id"], "rin_frame_idx": frame["frame_idx"], "rin_rank": frame["rank"],
                 "rin_source": frame["source"], "rin_seconds": frame["seconds"]}  # what a person sorts and reads by
        sample = fo.Sample(filepath=frame["path"], tags=frame["tags"], **found)
        sample.metadata = fo.ImageMetadata(width=frame["width"], height=frame["height"])
        for field, boxes in frame["labels"].items():
            sample[field] = fo.Detections(detections=[
                fo.Detection(label=b["class"], bounding_box=b["xywh"], confidence=b["score"]) for b in boxes
            ])
        for field, lines in frame["lines"].items():
            sample[field] = fo.Polylines(polylines=[
                fo.Polyline(label=ln["label"], points=[ln["points"]], closed=False, filled=False) for ln in lines
            ])
        if spec["draw_field"]:  # what the person edits: empty, or a run's boxes to start from
            sample[spec["draw_field"]] = fo.Detections(detections=[
                fo.Detection(label=b["class"], bounding_box=b["xywh"]) for b in frame["start"]
            ])
        if grouped:
            group = fo.Group()
            sample["group"] = group.element("frame")
            clip = fo.Sample(filepath=frame["clip"], group=group.element("clip"), **found)
            meta = frame["clip_meta"]  # the clip is cut to even sizes for H.264
            clip.metadata = fo.VideoMetadata(
                frame_width=frame["width"] - frame["width"] % 2, frame_height=frame["height"] - frame["height"] % 2,
                frame_rate=meta["rate"], total_frame_count=meta["frames"], duration=meta["frames"] / meta["rate"],
                mime_type="video/mp4")
            samples.append(clip)
        samples.append(sample)
    dataset.add_samples(samples)
    dataset.info = spec["info"]  # what it was built from, read back by "dump" for provenance
    # Every label layer shown, plus the rank on each frame, so the person sees where they are.
    labels = [n for n, f in dataset.get_field_schema().items()
              if isinstance(f, fo.EmbeddedDocumentField) and issubclass(f.document_type, fo.Label)]
    dataset.app_config.active_fields = fo.ActiveFields(paths=[*labels, "rin_rank"])
    dataset.save()

    if spec["draw_field"]:
        field = spec["draw_field"]
        schema = dataset.generate_label_schemas(field, scan_samples=False)
        # The class picker: a radio list, one click per box (FiftyOne requires a radio or dropdown for
        # `classes`; the user preferred the radio). With a box selected the arrow keys move the radio
        # and change its class: press Esc to deselect before moving to the next frame (M7 2c).
        schema.update(classes=spec["classes"], component="radio", default=spec["classes"][0])
        dataset.set_label_schemas({field: schema})
        dataset.activate_label_schemas(field)
    print(f"FiftyOne dataset {name!r}: {len(samples)} frames, label fields {sorted(spec['label_fields'])}, "
          f"draw into {spec['draw_field']!r}", flush=True)


def dump(spec: dict) -> None:
    if not fo.dataset_exists(spec["name"]):
        raise SystemExit(f"No FiftyOne dataset {spec['name']!r}")
    dataset = fo.load_dataset(spec["name"])
    field = spec["field"]
    if field not in dataset.get_field_schema():
        raise SystemExit(f"Dataset {spec['name']!r} has no field {field!r}")
    frames = []
    stills = dataset.select_group_slices("frame") if dataset.media_type == "group" else dataset
    for sample in stills.select_fields(["rin_media_id", "rin_frame_idx", field, "last_modified_at"]):
        drawn = sample[field].detections if sample[field] is not None else []
        frames.append({
            "media_id": sample["rin_media_id"], "frame_idx": sample["rin_frame_idx"], "tags": list(sample.tags),
            "boxes": [{"class": d.label, "xywh": list(d.bounding_box)} for d in drawn],
            "modified_at": sample.last_modified_at.isoformat(),
        })
    Path(spec["out"]).write_text(json.dumps({"frames": frames, "info": dataset.info, "fiftyone": fo.__version__}))
    print(f"{sum(len(f['boxes']) for f in frames)} boxes on {len(frames)} frames read from {spec['name']!r}.{field}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: job.py <spec.json>")
    spec = json.loads(Path(sys.argv[1]).read_text())
    {"load": load, "dump": dump}[spec["command"]](spec)
