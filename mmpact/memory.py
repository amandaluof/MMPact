"""Turn a saved summary into the memory that is shown to the QA model.

A multimodal summary is Markdown with image references such as::

    ![caption](source:frame_014?crop=100,200,900,800&scale=50)

Each valid reference is replaced by its caption followed by the cropped and
downscaled source image. Handling policy (``structured_image_memory/v4``):

* Crop coordinates are relative integers on a 0-1000 grid; scale is a percentage.
  Cropping happens before downscaling.
* An invalid or very small crop falls back to the full frame, keeping the scale.
* A malformed reference or an unknown image ID stays in the text as written.
* Only the returned final content is used. An empty summary gives an empty memory,
  and a summary cut off at the output limit is used as returned.

Every handling event is recorded as an alert. A text-only summary is used
literally and is never parsed for image references.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

from .data import sha256_file

POLICY = "structured_image_memory/v4"
TEXT_POLICY = "literal_text_memory/v1"
MEMORY_PREFIX = "Compacted history:\n"
MIN_CROP_SIDE = 32


def references(raw: str):
    """Yield ``(start, end, caption, address)`` for inline image references.

    Caption brackets may be balanced or escaped. Malformed starts are left in the
    text and scanning resumes at the next ``![``.
    """
    position = 0
    while True:
        start = raw.find("![", position)
        if start < 0:
            return
        position = start + 2
        escapes = len(raw[:start]) - len(raw[:start].rstrip("\\"))
        if escapes % 2:
            continue
        depth, i = 1, start + 2
        while i < len(raw) and depth:
            if raw[i] == "\\":
                i += 2
                continue
            if raw[i] == "\n" or raw.startswith("![", i):
                break
            if raw[i] == "[":
                depth += 1
            elif raw[i] == "]":
                depth -= 1
            i += 1
        if depth:
            continue
        end_caption = i - 1
        # Narrow repair for one redundant closing bracket: ![caption]](source:...)
        if raw[i:i + 2] == "](" and not any(c in raw[start + 2:end_caption] for c in "[]\n"):
            i += 1
        while i < len(raw) and raw[i] in " \t":
            i += 1
        if i >= len(raw) or raw[i] != "(":
            continue
        end = raw.find(")", i + 1)
        if end < 0 or "\n" in raw[i:end] or "![" in raw[i:end]:
            continue
        yield start, end + 1, raw[start + 2:end_caption], raw[i + 1:end]
        position = end + 1


def image_spec(caption: str, address: str, sources: dict) -> dict:
    url = urlsplit(address)
    if (any(c.isspace() for c in address) or url.scheme != "source" or url.netloc
            or url.fragment or url.path not in sources):
        raise ValueError("Image address must reference a supplied source ID")
    params = parse_qsl(url.query, keep_blank_values=True, strict_parsing=True)
    if len(dict(params)) != len(params) or any(key not in ("crop", "scale") for key, _ in params):
        raise ValueError("Unknown or repeated image transform parameter")
    spec = {"source_id": url.path, "caption": caption}
    for key, value in params:
        if not re.fullmatch(r"\d+(,\d+)*", value):
            raise ValueError("Transform must use nonnegative integers")
        values = [int(v) for v in value.split(",")]
        if len(values) != (4 if key == "crop" else 1):
            raise ValueError("Invalid transform arity")
        if key == "scale" and not 1 <= values[0] <= 100:
            raise ValueError("Scale must be between 1 and 100")
        spec[key] = values if key == "crop" else values[0]
    return spec


def materialize_parts(raw: str, sources: list, output) -> tuple:
    """Return ``(parts, assets, alerts)`` for a nonempty multimodal summary.

    ``sources`` lists the images supplied to the summary model as
    ``{"source_id", "path", "size": [w, h], "sha256"}``. Images are written to
    ``output`` as ``ref_NN.png``. Model text is never reparsed afterwards.
    """
    from PIL import Image

    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Empty summary has no usable content")
    by_id = {source["source_id"]: source for source in sources}
    if len(by_id) != len(sources):
        raise ValueError("Duplicate source IDs")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    parts = [{"type": "text", "text": MEMORY_PREFIX}]
    assets, alerts, spans = [], [], []
    position = 0
    for start, end, caption, address in references(raw):
        if start > position:
            parts.append({"type": "text", "text": raw[position:start]})
        reference = raw[start:end]
        try:
            normalized_address = address
            prefix = re.fullmatch(r"source:frame:(frame_\d+(?:_record\d+)?)(\?[^\s)]*)?", address)
            if prefix and prefix[1] in by_id:
                normalized_address = "source:" + prefix[1] + (prefix[2] or "")
            spec = image_spec(caption, normalized_address, by_id)
            source = by_id[spec["source_id"]]
            if sha256_file(source["path"]) != source["sha256"]:
                raise ValueError("Source image changed")
            w, h = source["size"]
            box = [0, 0, w, h]
            if "crop" in spec:
                x1, y1, x2, y2 = spec["crop"]
                box = [x1 * w // 1000, y1 * h // 1000, -(-x2 * w // 1000), -(-y2 * h // 1000)]
            minimum = max(1, min(MIN_CROP_SIDE, w // 4, h // 4))
            fallback = None
            if not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h
                    and box[2] - box[0] >= minimum and box[3] - box[1] >= minimum):
                fallback = {"kind": "invalid_crop_to_full", "reference": reference,
                            "source_id": spec["source_id"], "requested_crop": spec.get("crop"),
                            "pixel_crop": box, "action": "full frame, scale kept"}
                box = [0, 0, w, h]
            scale = spec.get("scale", 100)
            size = [max(1, round((box[2] - box[0]) * scale / 100)),
                    max(1, round((box[3] - box[1]) * scale / 100))]
            path = output / f"ref_{len(assets) + 1:02d}.png"
            if path.exists():
                raise FileExistsError(path)
            with Image.open(source["path"]) as image:
                if list(image.size) != [w, h]:
                    raise ValueError("Source dimensions changed")
                (image.convert("RGBA" if image.mode == "RGBA" else "RGB")
                 .crop(box).resize(size, Image.Resampling.LANCZOS).save(path))
            asset = {"path": str(path.resolve()), "sha256": sha256_file(path),
                     "source_id": spec["source_id"], "source_sha256": source["sha256"],
                     "requested": spec, "crop": box, "size": size,
                     "reference": reference, "offset": start}
            assets.append(asset)
            normalized_reference = f"![{caption}]({normalized_address})"
            if normalized_reference != reference:
                alerts.append({"kind": "format_repair", "offset": start, "reference": reference,
                               "normalized_reference": normalized_reference,
                               "action": "normalized redundant reference syntax; source ID verified"})
            if fallback:
                alerts.append(fallback)
            parts.extend([{"type": "text", "text": caption},
                          {"type": "image", "image_id": f"ref_{len(assets):02d}", "path": asset["path"]}])
        except (ValueError, OSError) as exc:
            if isinstance(exc, FileExistsError):
                raise
            parts.append({"type": "text", "text": reference})
            alerts.append({"kind": "image_unavailable", "reference": reference, "offset": start,
                           "reason": str(exc), "action": "kept reference as text; continued QA"})
        spans.append((start, end))
        position = end
    if position < len(raw):
        parts.append({"type": "text", "text": raw[position:]})
    for match in re.finditer(r"!\[|source:frame_[^\s)]+", raw):
        if not any(a <= match.start() < b for a, b in spans):
            alerts.append({"kind": "unresolved_image_references", "offset": match.start(),
                           "reference": match[0], "action": "kept as text; continued QA"})
    if not assets:
        alerts.append({"kind": "no_image_references", "action": "text-only memory"})
    return parts, assets, alerts


def build_memory(raw: str, finish_reason: str, output_mode: str, sources: list, folder) -> dict:
    """Write ``content.json``, ``alerts.json`` and ``report.json`` for one summary.

    ``output_mode`` is ``"multimodal"`` or ``"text"``. Image paths inside
    ``content.json`` are relative to ``folder`` so a run directory can be moved.
    """
    if finish_reason not in ("stop", "length"):
        raise ValueError("Only a terminal summary (finish_reason stop or length) can become a memory")
    if output_mode not in ("multimodal", "text"):
        raise ValueError(f"Unknown output mode: {output_mode}")
    folder = Path(folder)
    if folder.exists():
        raise FileExistsError(folder)
    folder.mkdir(parents=True)
    empty = not raw.strip()
    (folder / "raw_output.txt").write_text(raw, encoding="utf-8")
    if output_mode == "text":
        parts, assets, alerts = [{"type": "text", "text": MEMORY_PREFIX + ("" if empty else raw)}], [], []
    elif empty:
        parts, assets, alerts = [{"type": "text", "text": MEMORY_PREFIX}], [], []
    else:
        parts, assets, alerts = materialize_parts(raw, sources, folder / "images")
    if empty:
        alerts.append({"kind": "empty_summary", "action": "continued QA with empty memory"})
    if finish_reason == "length":
        alerts.append({"kind": "incomplete_summary", "finish_reason": finish_reason,
                       "action": "continued QA with returned content only; no regeneration"})
    degraded = any(a["kind"] in ("image_unavailable", "unresolved_image_references") for a in alerts)
    complete = finish_reason == "stop" and not empty
    status = ("empty_memory" if empty else "partial_generation" if not complete
              else "usable_with_image_errors" if degraded else "complete")
    for item in parts + assets:
        if item.get("path"):
            item["path"] = str(Path(item["path"]).relative_to(folder.resolve()))
    report = {"policy": POLICY if output_mode == "multimodal" else TEXT_POLICY, "status": status,
              "generation_complete": complete, "empty_memory": empty, "finish_reason": finish_reason,
              "image_parse_complete": not degraded, "retained_images": len(assets), "alerts": alerts}
    _save(folder / "content.json", {"parts": parts, "images": assets})
    _save(folder / "alerts.json", alerts)
    _save(folder / "report.json", report)
    return report


def load_memory_parts(folder) -> list:
    """Load memory parts with image paths resolved against the memory folder."""
    folder = Path(folder).resolve()
    parts = json.loads((folder / "content.json").read_text(encoding="utf-8"))["parts"]
    for part in parts:
        if part["type"] == "image":
            path = (folder / part["path"]).resolve()
            if not path.is_relative_to(folder):
                raise ValueError("Memory image escapes its folder")
            part["path"] = str(path)
    return parts


def cost_parts(parts: list) -> list:
    """Memory parts without the fixed ``Compacted history:`` wrapper, for token counting."""
    parts = [dict(part) for part in parts]
    if not parts or not parts[0].get("text", "").startswith(MEMORY_PREFIX):
        raise ValueError("Unexpected memory wrapper")
    parts[0]["text"] = parts[0]["text"][len(MEMORY_PREFIX):]
    return [part for part in parts if part["type"] != "text" or part["text"]]


def _save(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
