"""Save reports without silently replacing earlier results."""

from pathlib import Path


def ensure_writable(path: Path, overwrite: bool) -> None:
    """Call before a long run, so that a name clash is found before the work is done."""
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path.name} already exists. Use --overwrite to replace it.")


def write_report(path: Path, text: str, overwrite: bool) -> None:
    ensure_writable(path, overwrite)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
