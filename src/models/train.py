"""
Offline training pipeline for the Dota 2 prediction model.
Reads existing local data, engineers features, trains, and evaluates.
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.data.match_filters import is_ranked_match
from src.models.draft_features import DraftStats
from src.models.features import FeatureEngineer
from src.models.xgboost_model import DotaXGBoostModel
from src.utils.config import Config, ensure_directory

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def ranked_matches_only(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only rows explicitly identified as ranked OpenDota lobbies."""
    if "lobby_type" not in df.columns:
        logger.warning("Dataset has no lobby_type and cannot be verified as ranked")
        return pd.DataFrame(columns=df.columns)
    return df[df["lobby_type"].eq(7)].copy()


def load_latest_raw_partition(raw_dir: Path = Path("data/raw")) -> pd.DataFrame:
    """Load ranked detail rows from the most recently updated raw patch."""
    manifests = sorted(
        raw_dir.glob("patch_*/manifest.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for manifest_path in manifests:
        partition = manifest_path.parent
        rows = []
        try:
            for source in sorted(partition.glob("matches_*.jsonl")):
                with source.open(encoding="utf-8") as stream:
                    for line in stream:
                        match = json.loads(line)
                        if is_ranked_match(match):
                            rows.append(match)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("Could not load raw partition %s: %s", partition, exc)
            continue
        if rows:
            logger.info("Loaded %s ranked matches from raw partition %s", len(rows), partition)
            return pd.DataFrame(rows)
    return pd.DataFrame()


def load_training_data(config: dict) -> pd.DataFrame:
    """Load existing ranked data without making network requests."""

    data_dir = Path(config.get("data_dir", "./data/processed"))
    ensure_directory(data_dir)

    required_detail_columns = {
        "players",
        "tower_status_radiant",
        "tower_status_dire",
        "barracks_status_radiant",
        "barracks_status_dire",
    }

    # Prefer an existing dataset only when it contains the new detailed fields.
    candidate_files = [
        data_dir / "dota2_snapshot_features.parquet",
        data_dir / "dota2_training_dataset_detailed.parquet",
        data_dir / "dota2_training_dataset_1000.parquet",
    ]
    for phase2_file in candidate_files:
        if not phase2_file.exists():
            continue
        logger.info(f"Loading dataset from {phase2_file}")
        try:
            df = pd.read_parquet(phase2_file)
            df = ranked_matches_only(df)
            if df.empty:
                logger.warning("Dataset contains no verified ranked matches")
                continue
            if "snapshot_seconds" in df.columns:
                logger.info(f"Loaded {len(df)} leakage-safe minute snapshots")
                return df
            if required_detail_columns.issubset(df.columns):
                logger.info(f"Loaded {len(df)} detailed matches")
                return df
            logger.warning(
                "Existing dataset has no player/building details; recollection is required"
            )
        except Exception as e:
            logger.warning(f"Could not load dataset: {e}")

    # A raw patch is usable before it reaches its final byte target. Prefer it
    # over the legacy cache so a growing ranked collection is never hidden by a
    # stale Parquet file and training does not need another OpenDota download.
    raw_df = load_latest_raw_partition(Path("data/raw"))
    if not raw_df.empty and required_detail_columns.issubset(raw_df.columns):
        return raw_df

    # Try loading cached training data
    data_file = data_dir / "matches_data.parquet"
    if data_file.exists():
        logger.info(f"Loading existing data from {data_file}")
        try:
            df = pd.read_parquet(data_file)
            df = ranked_matches_only(df)
            if df.empty:
                logger.warning("Cached dataset contains no verified ranked matches")
            elif required_detail_columns.issubset(df.columns):
                logger.info(f"Loaded {len(df)} detailed matches from cache")
                return df
            else:
                logger.warning("Cached dataset is summary-only; recollection is required")
        except Exception as e:
            logger.warning(f"Could not load cached data: {e}")

    logger.error(
        "No usable ranked dataset found. Run collect_patch_data.py first; "
        "training never downloads data."
    )
    return pd.DataFrame()


def prepare_data(matches_df: pd.DataFrame) -> tuple:
    """Prepare data for model training"""

    logger.info("Engineering features...")
    engineer = FeatureEngineer()

    matches_df = matches_df.sort_values(["start_time", "match_id"]).reset_index(drop=True)
    if "snapshot_seconds" in matches_df.columns:
        features_df = matches_df
        engineer.feature_names = features_df.columns.tolist()
    else:
        features_df = engineer.engineer_features(matches_df)

    # Learn draft statistics from the chronological training split only. Training
    # rows use leave-one-out values; validation/test never influence the lookup.
    n = len(features_df)
    n_test = max(1, int(n * 0.15))
    n_val = max(1, int(n * 0.15))
    n_train = n - n_test - n_val
    if n_train > 0:
        aligned_matches = matches_df.loc[features_df.index].copy()
        reference = aligned_matches.iloc[:n_train].drop_duplicates("match_id", keep="first")
        engineer.draft_stats = DraftStats().fit(reference)
        draft_features = engineer.draft_stats.transform(aligned_matches)
        draft_features.iloc[:n_train] = engineer.draft_stats.transform(
            aligned_matches.iloc[:n_train], leave_one_out=True
        )
        features_df = pd.concat([features_df, draft_features], axis=1)
        # Hero IDs remain available to build drafts and label the dashboard, but
        # numeric identifiers themselves are not meaningful ordered model inputs.
        direct_hero_id_features = [
            column
            for column in features_df
            if column
            in {
                "radiant_avg_hero_id",
                "dire_avg_hero_id",
                "radiant_max_hero_id",
                "dire_max_hero_id",
            }
            or column.startswith(("radiant_hero_", "dire_hero_"))
        ]
        features_df = features_df.drop(columns=direct_hero_id_features)
        engineer.feature_names = features_df.columns.tolist()

    logger.info(f"Created features dataframe with shape {features_df.shape}")

    # Split data
    train_df, val_df, test_df = engineer.prepare_training_data(
        features_df, test_size=0.15, validation_size=0.15
    )

    return train_df, val_df, test_df, engineer


def train_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: dict,
    draft_stats: DraftStats | None = None,
) -> DotaXGBoostModel:
    """Train XGBoost model"""

    logger.info("Training XGBoost model...")

    # Prepare data
    identifiers = ["match_id", "start_time", "radiant_win"]
    X_train = train_df.drop(identifiers, axis=1, errors="ignore")
    y_train = train_df["radiant_win"].astype(int)

    X_val = val_df.drop(identifiers, axis=1, errors="ignore")
    y_val = val_df["radiant_win"].astype(int)

    X_test = test_df.drop(identifiers, axis=1, errors="ignore")
    y_test = test_df["radiant_win"].astype(int)

    # Create model with config
    model_config = {
        "max_depth": config.get("xgb_max_depth", 6),
        "learning_rate": config.get("xgb_learning_rate", 0.1),
        "n_estimators": config.get("xgb_n_estimators", 200),
        "subsample": config.get("xgb_subsample", 0.8),
        "colsample_bytree": config.get("xgb_colsample_bytree", 0.8),
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "random_state": 42,
        "n_jobs": -1,
        "verbosity": 1,
    }

    model = DotaXGBoostModel(config=model_config)
    model.draft_stats = draft_stats.to_dict() if draft_stats is not None else None

    # Train
    calibration_start = len(X_val) // 2
    model.train(
        X_train,
        y_train,
        X_val.iloc[:calibration_start],
        y_val.iloc[:calibration_start],
        early_stopping_rounds=20,
    )
    model.calibrate(X_val.iloc[calibration_start:], y_val.iloc[calibration_start:])

    # Evaluate
    logger.info("Evaluating model...")
    eval_results = model.evaluate(X_test, y_test)

    logger.info("=" * 50)
    logger.info("MODEL EVALUATION RESULTS")
    logger.info("=" * 50)
    logger.info(f"Accuracy:  {eval_results['accuracy']:.4f}")
    logger.info(f"AUC Score: {eval_results['auc']:.4f}")
    logger.info(f"Precision: {eval_results['precision']:.4f}")
    logger.info(f"Recall:    {eval_results['recall']:.4f}")
    logger.info(f"F1 Score:  {eval_results['f1']:.4f}")
    logger.info(f"Brier:    {eval_results['brier_score']:.4f}")
    logger.info(f"Log Loss: {eval_results['log_loss']:.4f}")
    logger.info("=" * 50)

    # Cross-validation
    logger.info("Running cross-validation...")
    if len(X_train) > 200_000:
        step = max(1, len(X_train) // 200_000)
        X_cv = X_train.iloc[::step]
        y_cv = y_train.iloc[::step]
        logger.info(f"Using {len(X_cv)} chronologically distributed samples for cross-validation")
    else:
        X_cv, y_cv = X_train, y_train
    cv_results = model.cross_validate(X_cv, y_cv, cv_folds=5)
    logger.info(f"CV Scores: {cv_results['cv_fold_scores']}")
    logger.info(
        f"Mean CV Score: {cv_results['mean_cv_score']:.4f} (+/- {cv_results['std_cv_score']:.4f})"
    )

    # Save model
    model_dir = ensure_directory("./models")
    model_path = model_dir / f"dota2_xgboost_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
    model.save(str(model_path))

    # Also save as latest
    latest_path = model_dir / "dota2_xgboost_model_latest.pkl"
    model.save(str(latest_path))

    logger.info(f"Model saved to {model_path}")

    return model


def main():
    """Main training pipeline"""

    logger.info("=" * 60)
    logger.info("DOTA 2 PREDICTION MODEL - TRAINING PIPELINE")
    logger.info("=" * 60)

    # Load configuration
    config = Config.load()
    logger.info("Configuration loaded from config/config.yaml")

    # Create data directories
    ensure_directory("./data/raw")
    ensure_directory("./data/processed")
    ensure_directory("./models")

    try:
        # Step 1: Local data loading
        logger.info("\n" + "=" * 60)
        logger.info("STEP 1: LOAD LOCAL RANKED DATA")
        logger.info("=" * 60)
        matches_df = load_training_data(config)

        if len(matches_df) == 0:
            logger.error("No local ranked data is available for training")
            return False

        logger.info(f"Total matches: {len(matches_df)}")

        # Step 2: Feature Engineering
        logger.info("\n" + "=" * 60)
        logger.info("STEP 2: FEATURE ENGINEERING")
        logger.info("=" * 60)
        train_df, val_df, test_df, engineer = prepare_data(matches_df)

        logger.info(f"Training samples: {len(train_df)}")
        logger.info(f"Validation samples: {len(val_df)}")
        logger.info(f"Test samples: {len(test_df)}")

        # Step 3: Model Training
        logger.info("\n" + "=" * 60)
        logger.info("STEP 3: MODEL TRAINING")
        logger.info("=" * 60)
        train_model(train_df, val_df, test_df, config, engineer.draft_stats)

        # Step 4: Summary
        logger.info("\n" + "=" * 60)
        logger.info("TRAINING COMPLETE")
        logger.info("=" * 60)
        logger.info("Next steps:")
        logger.info("1. Review model performance above")
        logger.info("2. Run dashboard: python -m streamlit run streamlit_app.py")
        logger.info("3. Start API: python -m src.api.prediction_api")
        logger.info("=" * 60)

        return True

    except Exception as e:
        logger.error(f"Training pipeline failed: {e}", exc_info=True)
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
