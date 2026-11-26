"""Prompt rendering for summary generation and summary-conditioned QA.

The prompt files under ``mmpact/prompts`` are byte-identical to the ones used
for the paper experiments; ``SOURCES.json`` records their SHA-256 digests.
"""
from __future__ import annotations

import hashlib
import json
from importlib.resources import files
from pathlib import Path

from . import LEVELS

# method -> (prompt directory, mode instruction file, final instruction file)
_METHOD_FILES = {
    "mmpact": ("mmpact", "multimodal.txt", "final_multimodal.txt"),
    "text_only": ("text_only", "text.txt", "final.txt"),
}
# Whether the summary output may contain image references.
OUTPUT_MODE = {"mmpact": "multimodal", "text_only": "text"}


def prompt_root() -> Path:
    return Path(str(files("mmpact") / "prompts"))


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def render_summary_prompt(method: str, level: str, prompt_dir: str | Path | None = None) -> dict:
    """Return the system and final instructions for one method and budget level.

    ``prompt_dir`` overrides the packaged prompt directory; it must contain
    ``common.txt``, ``profile.json`` and the method's mode and final files.
    """
    if method not in _METHOD_FILES:
        raise ValueError(f"Unknown method: {method}")
    folder_name, mode_file, final_file = _METHOD_FILES[method]
    folder = Path(prompt_dir) if prompt_dir is not None else prompt_root() / folder_name
    definitions = json.loads(_read(folder / "profile.json"))["detail_instructions"]
    if level not in definitions:
        raise ValueError(f"Unknown budget level: {level} (expected one of {list(definitions)})")
    system = _read(folder / "common.txt") + "\n" + _read(folder / mode_file)
    final = _read(folder / final_file).format(
        text_detail_level=level, detail_instruction=definitions[level])
    return {"system": system, "final": final}


def render_qa_prompt() -> dict:
    folder = prompt_root() / "qa"
    return {"system": _read(folder / "system.txt"), "final": _read(folder / "final.txt")}


def prompt_digests() -> dict:
    """SHA-256 of every packaged prompt file, for run provenance."""
    root = prompt_root()
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob("*")) if path.is_file() and path.name != "SOURCES.json"}


def check_levels(levels) -> list:
    unknown = [level for level in levels if level not in LEVELS]
    if unknown:
        raise ValueError(f"Unknown budget levels: {unknown}")
    return list(levels)
