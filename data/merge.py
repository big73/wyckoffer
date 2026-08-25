"""
merge_datasets.py — Dataset Acquisition & Class Remapping
=========================================================
Downloads Roboflow Universe public datasets, remaps heterogeneous class labels
to the 9-class canonical chartist pattern taxonomy, validates coordinate
bounds, and writes YOLO-formatted outputs to a merged output directory.

Usage
-----
    python merge_datasets.py \\
        --config dataset_config.yaml \\
        --output ./data/merged \\
        --download-dir ./data/downloads \\
        [--api-key <ROBOFLOW_API_KEY>]

If ``--api-key`` is omitted, the ``ROBOFLOW_API_KEY`` environment variable is
used.

Install dependencies first
--------------------------
    uv sync

Adding a new source dataset
---------------------------
1. Append an entry under ``sources:`` in ``dataset_config.yaml``.
2. Fill in the Roboflow ``workspace``, ``project`` slug, and ``version``.
3. Add a ``label_map:`` block mapping every source class name string to one of
   the 9 canonical class names defined in ``canonical_classes``.
4. **No code changes are required.**
"""
from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Optional

import yaml

__all__ = [
    "load_source_config",
    "build_label_map",
    "build_id_remap",
    "validate_and_remap_annotation",
    "process_dataset",
]

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_source_config(path: "Path | str") -> dict:
    """Parse ``dataset_config.yaml`` and return the full config dict.

    Returns
    -------
    dict with keys:

    * ``canonical_classes`` — ordered list of canonical class name strings;
      position equals YOLO class index.
    * ``sources`` — list of source dataset descriptor dicts.
    """
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return cfg


def build_label_map(
    source_label_map: "dict[str, str]",
    canonical_classes: "list[str]",
) -> "dict[str, int]":
    """Map source label strings to canonical class indices.

    Parameters
    ----------
    source_label_map:
        Mapping of source label name → canonical label name, as defined in
        the ``label_map`` block of each source in ``dataset_config.yaml``.
    canonical_classes:
        Ordered list of canonical class names; position equals class index.

    Returns
    -------
    dict mapping source label name → canonical class index (0-based).

    Raises
    ------
    KeyError
        If a canonical label referenced in ``source_label_map`` does not exist
        in ``canonical_classes``.
    """
    result: "dict[str, int]" = {}
    for src_label, canonical_label in source_label_map.items():
        if canonical_label not in canonical_classes:
            raise KeyError(
                f"Canonical label '{canonical_label}' not found in "
                f"canonical_classes. Check the label_map for source label "
                f"'{src_label}' in dataset_config.yaml."
            )
        result[src_label] = canonical_classes.index(canonical_label)
    return result


def build_id_remap(
    source_classes: "list[str]",
    label_map: "dict[str, int]",
) -> "dict[int, int]":
    """Map source dataset class indices to canonical class indices.

    Parameters
    ----------
    source_classes:
        Ordered list of class names from the source ``data.yaml`` (position
        equals source class index).
    label_map:
        Output of :func:`build_label_map` — source label name → canonical index.

    Returns
    -------
    dict mapping source class index → canonical class index.

    Raises
    ------
    KeyError
        If a source class name has no entry in ``label_map``.
    """
    remap: "dict[int, int]" = {}
    for idx, name in enumerate(source_classes):
        if name not in label_map:
            logger.warning(
                "Source class '%s' (index %d) has no mapping in label_map. "
                "Annotations for this class will be dropped.",
                name,
                idx,
            )
            continue
        remap[idx] = label_map[name]
    return remap


def validate_and_remap_annotation(
    line: str,
    id_remap: "dict[int, int]",
) -> "Optional[str]":
    """Parse one YOLO ``.txt`` line, validate coordinate bounds, remap class.

    YOLO format::

        <class_id> <x_center> <y_center> <width> <height>

    All coordinate values must lie in ``[0, 1]``; ``width`` and ``height``
    must be strictly greater than ``0``.

    Parameters
    ----------
    line:
        A single raw line from a YOLO annotation ``.txt`` file.
    id_remap:
        Mapping of source class index → canonical class index.

    Returns
    -------
    Remapped annotation line (6-decimal-place coordinates) or ``None`` if the
    annotation is corrupt (out-of-bounds coords, zero-area box, unmapped
    class, or malformed format).
    """
    parts = line.strip().split()
    if len(parts) != 5:
        return None

    try:
        src_id = int(parts[0])
        x, y, w, h = (
            float(parts[1]),
            float(parts[2]),
            float(parts[3]),
            float(parts[4]),
        )
    except ValueError:
        return None

    # Coordinate bounds: all values must be in [0, 1]
    for val in (x, y, w, h):
        if not (0.0 <= val <= 1.0):
            return None

    # Non-zero area: width and height must be strictly positive
    if w <= 0.0 or h <= 0.0:
        return None

    # Class remapping
    if src_id not in id_remap:
        return None

    canonical_id = id_remap[src_id]
    return f"{canonical_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"


def process_dataset(
    source_name: str,
    source_root: Path,
    id_remap: "dict[int, int]",
    output_dir: Path,
) -> dict:
    """Process all splits of a source dataset, remap annotations, write outputs.

    Walks ``train/``, ``valid/``, and ``test/`` subdirectories of
    ``source_root``, remaps class indices in every ``.txt`` annotation file,
    and writes de-duplicated outputs to::

        output_dir/labels/<source_name>_<filename>.txt
        output_dir/images/<source_name>_<stem>.<ext>

    The function is **idempotent**: re-running it with identical inputs
    produces byte-identical outputs.

    Parameters
    ----------
    source_name:
        Short identifier for the source dataset, used as a filename prefix
        to prevent collisions when merging multiple sources.
    source_root:
        Root directory of the downloaded Roboflow dataset (contains
        ``train/``, ``valid/``, ``test/`` subdirectories).
    id_remap:
        Mapping of source class index → canonical class index.
    output_dir:
        Directory where merged ``labels/`` and ``images/`` subdirectories are
        written.

    Returns
    -------
    Drop report dict::

        {
            "source":  str,   # source_name
            "total":   int,   # annotation lines processed (excluding blanks)
            "dropped": int,   # lines dropped (corrupt or unmapped class)
            "kept":    int,   # lines successfully remapped and written
        }
    """
    output_dir = Path(output_dir)
    (output_dir / "labels").mkdir(parents=True, exist_ok=True)
    (output_dir / "images").mkdir(parents=True, exist_ok=True)

    total = 0
    dropped = 0

    # Check common splits, plus "" for unsplit datasets (just images/ and labels/ at root)
    for split in ("train", "valid", "val", "test", ""):
        if split:
            labels_dir = source_root / split / "labels"
            images_dir = source_root / split / "images"
        else:
            labels_dir = source_root / "labels"
            images_dir = source_root / "images"
            
        if not labels_dir.exists():
            continue

        logger.info("  Processing %s split...", split or "unsplit")
        
        for label_file in sorted(labels_dir.glob("*.txt")):
            out_label_path = output_dir / "labels" / f"{source_name}_{label_file.name}"

            raw_lines = label_file.read_text(encoding="utf-8").splitlines()
            valid_lines: "list[str]" = []

            for raw in raw_lines:
                if not raw.strip():
                    continue  # skip blank lines — not counted
                total += 1
                remapped = validate_and_remap_annotation(raw, id_remap)
                if remapped is None:
                    dropped += 1
                    logger.warning(
                        "[%s/%s] Dropped corrupt annotation in '%s': %r",
                        source_name,
                        split,
                        label_file.name,
                        raw.strip(),
                    )
                else:
                    valid_lines.append(remapped)

            content = ("\n".join(valid_lines) + "\n") if valid_lines else ""
            out_label_path.write_text(content, encoding="utf-8")

            # Copy corresponding image (try common extensions in order)
            if images_dir.exists():
                for ext in (".jpg", ".jpeg", ".png", ".webp"):
                    img_src = images_dir / (label_file.stem + ext)
                    if img_src.exists():
                        img_dst = (
                            output_dir / "images" / f"{source_name}_{img_src.name}"
                        )
                        shutil.copy2(img_src, img_dst)
                        break

    return {
        "source": source_name,
        "total": total,
        "dropped": dropped,
        "kept": total - dropped,
    }


# ---------------------------------------------------------------------------
# Download helpers (require `roboflow` package — not tested in unit tests)
# ---------------------------------------------------------------------------


def _download_source(source: dict, download_dir: Path, api_key: str) -> Path:
    """Download a single source dataset from Roboflow Universe.

    Returns the path to the downloaded dataset root directory.
    """
    try:
        from roboflow import Roboflow  # type: ignore[import]
    except ImportError:
        sys.exit(
            "The 'roboflow' package is not installed.\n"
            "Run:  uv sync  (or: uv add roboflow)"
        )

    rf_cfg = source["roboflow"]
    rf = Roboflow(api_key=api_key)
    project = rf.workspace(rf_cfg["workspace"]).project(rf_cfg["project"])
    version = project.version(int(rf_cfg["version"]))

    dest = download_dir / source["name"]
    # We pass overwrite=True because otherwise Roboflow SDK sees an empty directory and skips the download!
    dataset = version.download("yolov8", location=str(dest), overwrite=True)
    return Path(dataset.location)


def _write_merged_data_yaml(canonical_classes: "list[str]", output_dir: Path) -> None:
    """Write a consolidated ``data.yaml`` with the canonical class list.

    Note: train/val/test paths are left as the flat merged images directory.
    Ticket 02 will overwrite this file with proper stratified split paths.
    """
    data = {
        "nc": len(canonical_classes),
        "names": canonical_classes,
        # Placeholder paths — ticket 02 overwrites with real split paths
        "train": str(output_dir / "images"),
        "val": str(output_dir / "images"),
        "test": str(output_dir / "images"),
    }
    (output_dir / "data.yaml").write_text(
        yaml.dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: "list[str] | None" = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("dataset_config.yaml"),
        metavar="PATH",
        help="Path to dataset_config.yaml (default: dataset_config.yaml)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/merged"),
        metavar="DIR",
        help="Output directory for merged dataset (default: data/merged)",
    )
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=Path("data/downloads"),
        metavar="DIR",
        help=(
            "Directory for raw Roboflow downloads "
            "(default: data/downloads)"
        ),
    )
    parser.add_argument(
        "--api-key",
        default=None,
        metavar="KEY",
        help=(
            "Roboflow API key. Falls back to the ROBOFLOW_API_KEY "
            "environment variable if omitted."
        ),
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable DEBUG-level logging.",
    )
    return parser.parse_args(argv)


def main(argv: "list[str] | None" = None) -> None:  # noqa: D401
    """CLI entry point."""
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    api_key: str = args.api_key or os.environ.get("ROBOFLOW_API_KEY", "")
    if not api_key:
        sys.exit(
            "Roboflow API key not provided.\n"
            "Use --api-key <KEY>  or  export ROBOFLOW_API_KEY=<KEY>"
        )

    cfg = load_source_config(args.config)
    canonical_classes: "list[str]" = cfg["canonical_classes"]
    sources: "list[dict]" = cfg["sources"]

    logger.info("Canonical classes (%d): %s", len(canonical_classes), canonical_classes)
    logger.info("Sources to process: %d", len(sources))

    args.output.mkdir(parents=True, exist_ok=True)
    args.download_dir.mkdir(parents=True, exist_ok=True)

    all_reports: "list[dict]" = []

    for source in sources:
        name = source["name"]
        logger.info("── Downloading: %s", name)
        try:
            source_root = _download_source(source, args.download_dir, api_key)
        except Exception as e:
            logger.error("Failed to download %s: %s", name, e)
            continue

        # Parse the source's own data.yaml to resolve class index → class name
        source_data_yaml = source_root / "data.yaml"
        if not source_data_yaml.exists():
            # Sometimes Roboflow extracts into a nested project folder
            yaml_files = list(source_root.rglob("data.yaml"))
            if yaml_files:
                source_root = yaml_files[0].parent
                source_data_yaml = yaml_files[0]
            else:
                logger.error("Missing data.yaml in %s", source_root)
                continue

        with open(source_data_yaml, encoding="utf-8") as fh:
            source_data = yaml.safe_load(fh)
        
        raw_names = source_data.get("names", [])
        if isinstance(raw_names, dict):
            # YOLOv8 often uses {0: 'name1', 1: 'name2'}
            source_classes = [raw_names[i] for i in range(len(raw_names))]
        else:
            source_classes = raw_names
            
        logger.info("  Source classes: %s", source_classes)

        label_map = build_label_map(source["label_map"], canonical_classes)
        id_remap = build_id_remap(source_classes, label_map)

        report = process_dataset(name, source_root, id_remap, args.output)
        all_reports.append(report)
        logger.info(
            "  [%s] total=%d  kept=%d  dropped=%d",
            name,
            report["total"],
            report["kept"],
            report["dropped"],
        )

    _write_merged_data_yaml(canonical_classes, args.output)
    logger.info("Wrote data.yaml → %s", args.output / "data.yaml")

    total_all = sum(r["total"] for r in all_reports)
    dropped_all = sum(r["dropped"] for r in all_reports)
    logger.info(
        "── Done. Annotations total=%d  kept=%d  dropped=%d",
        total_all,
        total_all - dropped_all,
        dropped_all,
    )


if __name__ == "__main__":
    main()
