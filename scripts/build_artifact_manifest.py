"""Create a publishable checksum manifest for untracked model artifacts."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

MODEL_DIR = Path("models")
OUTPUT = Path("artifacts/model-manifest.json")
LATEST_MODELS = (
    "dota2_xgboost_model_latest.pkl",
    "dota2_random_forest_latest.pkl",
    "dota2_hybrid_latest.pkl",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_manifest(model_dir: Path = MODEL_DIR) -> dict:
    files = []
    for filename in LATEST_MODELS:
        path = model_dir / filename
        if path.exists():
            files.append({"name": filename, "bytes": path.stat().st_size, "sha256": sha256(path)})

    reports = sorted(
        model_dir.glob("model_comparison_*.json"), key=lambda path: path.stat().st_mtime
    )
    report = reports[-1] if reports else None
    return {
        "schema_version": 1,
        "project_version": "0.1.0",
        "artifact_set": "completed-match-20260827",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "artifact_policy": "Model binaries are distributed through trusted releases, not Git.",
        "warning": "Completed-match metrics contain final-state leakage and are not live forecasts.",
        "training_context": {
            "source": "Local ranked OpenDota patch 7.41 collection",
            "feature_schema": "118 detailed final-match inputs",
            "split": "Chronological 70% train / 15% validation / 15% test",
            "cutoff_policy": "Final state; not valid for pre-match or live forecasting",
        },
        "files": files,
        "comparison_report": json.loads(report.read_text(encoding="utf-8")) if report else None,
    }


if __name__ == "__main__":
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(build_manifest(), indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT}")
