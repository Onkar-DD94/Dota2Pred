"""Train comparison models on a reproducible random byte-sized raw-data sample."""

import argparse
import hashlib
import json
import logging
import random
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.match_filters import is_ranked_match
from src.models.compare_models import compare_models
from src.models.train import prepare_data
from src.utils.config import Config, ensure_directory

logger = logging.getLogger(__name__)

DEFAULT_SAMPLE_BYTES = 50_000_000
DEFAULT_SEED = 42


def raw_record_index(raw_dir: Path) -> list[tuple[Path, int, int]]:
    """Index JSONL records by file, byte offset, and encoded byte length."""
    records: list[tuple[Path, int, int]] = []
    for source in sorted(raw_dir.glob("patch_*/matches_*.jsonl")):
        with source.open("rb") as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if line.strip():
                    records.append((source, offset, len(line)))
    return records


def select_records(
    records: list[tuple[Path, int, int]],
    target_bytes: int,
    seed: int,
) -> tuple[list[tuple[Path, int, int]], int]:
    """Choose shuffled whole records without exceeding the requested byte size."""
    if target_bytes <= 0:
        raise ValueError("target_bytes must be greater than zero")
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    selected: list[tuple[Path, int, int]] = []
    selected_bytes = 0
    for record in shuffled:
        length = record[2]
        if selected_bytes + length <= target_bytes:
            selected.append(record)
            selected_bytes += length
    return selected, selected_bytes


def read_records(records: list[tuple[Path, int, int]]) -> pd.DataFrame:
    """Read indexed records while opening each source file only once."""
    rows: list[dict[str, Any]] = []
    streams = {}
    try:
        for source, offset, length in records:
            stream = streams.get(source)
            if stream is None:
                stream = source.open("rb")
                streams[source] = stream
            stream.seek(offset)
            row = json.loads(stream.read(length))
            if is_ranked_match(row):
                rows.append(row)
    finally:
        for stream in streams.values():
            stream.close()
    return pd.DataFrame(rows)


def sample_raw_matches(
    raw_dir: Path,
    target_bytes: int = DEFAULT_SAMPLE_BYTES,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    index = raw_record_index(raw_dir)
    if not index:
        raise ValueError(f"No raw match JSONL records found under {raw_dir}")
    selected, selected_bytes = select_records(index, target_bytes, seed)
    frame = read_records(selected)
    if len(frame) < 3:
        raise ValueError("The selected sample contains fewer than three ranked matches")
    match_ids = sorted(int(value) for value in frame["match_id"].tolist())
    digest = hashlib.sha256(",".join(map(str, match_ids)).encode("ascii")).hexdigest()
    metadata = {
        "requested_bytes": target_bytes,
        "selected_bytes": selected_bytes,
        "selected_matches": len(frame),
        "available_matches": len(index),
        "seed": seed,
        "match_ids_sha256": digest,
        "source_files": sorted({str(record[0]) for record in selected}),
    }
    return frame, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-bytes", type=int, default=DEFAULT_SAMPLE_BYTES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--label", default="sample-model")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    arguments = parser.parse_args()

    matches, sample = sample_raw_matches(arguments.raw_dir, arguments.sample_bytes, arguments.seed)
    logger.info(
        "Selected %s ranked matches using %s/%s bytes (seed %s)",
        sample["selected_matches"],
        sample["selected_bytes"],
        sample["requested_bytes"],
        sample["seed"],
    )
    train_df, val_df, test_df, engineer = prepare_data(matches)
    results, models = compare_models(train_df, val_df, test_df, Config.load(), engineer.draft_stats)

    model_dir = ensure_directory("models")
    artifacts = {}
    for name, model in models.items():
        path = model_dir / f"dota2_{name}_{arguments.label}.pkl"
        model.save(str(path))
        artifacts[name] = str(path)

    report = {
        "label": arguments.label,
        "sample": sample,
        "split_rows": {
            "train": len(train_df),
            "validation": len(val_df),
            "test": len(test_df),
        },
        "results": results,
        "artifacts": artifacts,
        "warning": (
            "Detailed final-match features contain outcome leakage; these metrics "
            "do not estimate pre-match prediction performance."
        ),
    }
    report_path = model_dir / f"{arguments.label}_comparison.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Comparison report: {report_path}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    main()
