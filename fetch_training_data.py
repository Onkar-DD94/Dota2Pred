"""
Script to fetch 1000 training matches from OpenDota API
and create a dataset for model training
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data.opendota_api import OpenDotaAPI
from src.models.roles import annotate_players_with_roles

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def fetch_matches_dataset(num_matches: int = 1000, batch_size: int = 100) -> pd.DataFrame:
    """
    Fetch matches from OpenDota API in batches

    Args:
        num_matches: Total number of matches to fetch
        batch_size: Matches per API request (max 100)

    Returns:
        DataFrame with match data
    """
    logger.info("=" * 70)
    logger.info(f"STARTING DATA COLLECTION: {num_matches} matches")
    logger.info("=" * 70)

    api = OpenDotaAPI(cache_dir="./data/cache")

    all_matches = []
    less_than_id = None
    num_batches = (num_matches // batch_size) + (1 if num_matches % batch_size else 0)

    for batch_num in range(num_batches):
        to_fetch = min(batch_size, num_matches - len(all_matches))

        if len(all_matches) >= num_matches:
            break

        logger.info(f"\n📥 Batch {batch_num + 1}/{num_batches}")
        logger.info(f"   Fetching {to_fetch} matches (Total: {len(all_matches)}/{num_matches})")

        try:
            matches = api.get_matches(limit=to_fetch, less_than_match_id=less_than_id)

            if not matches:
                logger.info("   ⚠️  No more matches available from API")
                break

            logger.info(f"   ✓ Received {len(matches)} matches")
            all_matches.extend(matches)

            # Get next batch ID
            less_than_id = matches[-1]["match_id"]

            logger.info(f"   ✓ Last match ID: {less_than_id}")

            # Rate limiting - be respectful to API
            if batch_num < num_batches - 1:
                logger.info("   ⏳ Rate limiting (2s delay)...")
                time.sleep(2)

        except Exception as e:
            logger.error(f"   ✗ Error in batch {batch_num + 1}: {e}")
            logger.info("   Retrying in 5 seconds...")
            time.sleep(5)
            continue

    logger.info(f"\n✓ Total matches collected: {len(all_matches)}")

    # Convert to DataFrame
    df = pd.DataFrame(all_matches)
    logger.info(f"✓ DataFrame shape: {df.shape}")

    return df


def enrich_with_match_details(df: pd.DataFrame, api: OpenDotaAPI = None) -> pd.DataFrame:
    """Fetch full records containing player metrics and building bitmasks.

    Detail responses are cached, so an interrupted collection can resume
    without downloading completed matches again.
    """
    api = api or OpenDotaAPI(cache_dir="./data/cache")
    details = []
    total = len(df)
    logger.info("Fetching full details for %s matches", total)
    for position, summary in enumerate(df.to_dict("records"), start=1):
        match_id = int(summary["match_id"])
        try:
            detail = api.get_match_details(match_id)
            if isinstance(detail.get("players"), list):
                detail["players"] = annotate_players_with_roles(detail["players"])
            for key in ("avg_rank_tier", "num_rank_tier", "skill"):
                if detail.get(key) is None and summary.get(key) is not None:
                    detail[key] = summary[key]
            details.append(detail)
        except Exception as exc:
            logger.warning("Skipping match %s: detail request failed: %s", match_id, exc)
        if position % 25 == 0 or position == total:
            logger.info("Match details: %s/%s (%s usable)", position, total, len(details))
    return pd.DataFrame(details)


def clean_and_process_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and process raw match data

    Args:
        df: Raw matches DataFrame

    Returns:
        Cleaned DataFrame
    """
    logger.info("\n" + "=" * 70)
    logger.info("PROCESSING & CLEANING DATA")
    logger.info("=" * 70)

    logger.info(f"\nInitial shape: {df.shape}")
    logger.info(f"Columns: {df.columns.tolist()}")

    # Remove rows with missing critical data
    critical_cols = ["match_id", "radiant_win", "duration"]
    if "skill" in df.columns:
        critical_cols.append("skill")

    df_clean = df.dropna(subset=critical_cols)
    logger.info(f"✓ After removing missing critical data: {df_clean.shape[0]} rows")

    # Remove very short games (< 5 minutes = 300 seconds)
    df_clean = df_clean[df_clean["duration"] >= 300]
    logger.info(f"✓ After removing games < 5 minutes: {df_clean.shape[0]} rows")

    # Remove very long games (> 120 minutes = 7200 seconds)
    df_clean = df_clean[df_clean["duration"] <= 7200]
    logger.info(f"✓ After removing games > 120 minutes: {df_clean.shape[0]} rows")

    # Detailed matches use a players array; public matches use team arrays.
    if "players" in df_clean.columns:
        df_clean = df_clean[
            df_clean["players"].apply(
                lambda value: isinstance(value, (list, tuple, np.ndarray)) and len(value) == 10
            )
        ]
    elif "radiant_team" in df_clean.columns and "dire_team" in df_clean.columns:
        df_clean = df_clean[df_clean["radiant_team"].notna()]
        df_clean = df_clean[df_clean["dire_team"].notna()]
    else:
        return pd.DataFrame()
    logger.info(f"After ensuring complete team data: {df_clean.shape[0]} rows")

    # Lobby type 7 is OpenDota's explicit ranked-match identifier. Skill and
    # average rank describe player level, not whether the lobby itself is ranked.
    if "lobby_type" not in df_clean.columns:
        logger.warning("Dataset has no lobby_type; no matches can be verified as ranked")
        return pd.DataFrame(columns=df_clean.columns)
    if "lobby_type" in df_clean.columns:
        df_clean = df_clean[df_clean["lobby_type"].eq(7)]
        logger.info(f"✓ After filtering for ranked games: {df_clean.shape[0]} rows")

    # Use avg_rank_tier if available (higher is better)
    if "avg_rank_tier" in df_clean.columns:
        # Keep games with rank tier data
        df_clean = df_clean[df_clean["avg_rank_tier"].notna()]
        logger.info(f"✓ After filtering for ranked tier data: {df_clean.shape[0]} rows")

    # Ensure radiant_win is boolean
    df_clean["radiant_win"] = df_clean["radiant_win"].astype(bool).astype(int)

    # Remove duplicates
    df_clean = df_clean.drop_duplicates(subset=["match_id"])
    logger.info(f"✓ After removing duplicates: {df_clean.shape[0]} rows")

    logger.info(f"\nFinal cleaned shape: {df_clean.shape}")
    logger.info(
        f"Radiant wins: {df_clean['radiant_win'].sum()} ({df_clean['radiant_win'].mean():.1%})"
    )
    logger.info(
        f"Duration range: {df_clean['duration'].min()/60:.1f} - {df_clean['duration'].max()/60:.1f} minutes"
    )

    return df_clean


def save_dataset(df: pd.DataFrame, output_path: str) -> str:
    """
    Save dataset to disk

    Args:
        df: DataFrame to save
        output_path: Path to save to

    Returns:
        Path where data was saved
    """
    logger.info("\n" + "=" * 70)
    logger.info("SAVING DATASET")
    logger.info("=" * 70)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save as Parquet (efficient columnar format)
    parquet_path = output_path.with_suffix(".parquet")
    df.to_parquet(parquet_path, index=False)
    logger.info(f"✓ Parquet saved: {parquet_path}")
    logger.info(f"  File size: {parquet_path.stat().st_size / (1024*1024):.2f} MB")

    # Save as CSV for easy inspection
    csv_path = output_path.with_suffix(".csv")
    df.to_csv(csv_path, index=False)
    logger.info(f"✓ CSV saved: {csv_path}")
    logger.info(f"  File size: {csv_path.stat().st_size / (1024*1024):.2f} MB")

    # Save sample data info
    info_path = output_path.parent / f"{output_path.stem}_info.txt"
    with open(info_path, "w") as f:
        f.write("DATASET INFORMATION\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Total rows: {len(df)}\n")
        f.write(f"Total columns: {len(df.columns)}\n")
        f.write(f"Radiant win rate: {df['radiant_win'].mean():.2%}\n")
        f.write(f"Average game duration: {df['duration'].mean()/60:.1f} minutes\n")
        if "skill" in df.columns:
            f.write(f"Skill levels: {sorted(df['skill'].unique())}\n")
        f.write(f"\nColumns:\n")
        for col in df.columns:
            f.write(f"  - {col}\n")

    logger.info(f"✓ Info saved: {info_path}")

    return str(parquet_path)


def display_dataset_stats(df: pd.DataFrame):
    """Display statistics about the dataset"""
    logger.info("\n" + "=" * 70)
    logger.info("DATASET STATISTICS")
    logger.info("=" * 70)

    logger.info(f"\n📊 Overall")
    logger.info(f"  Total matches: {len(df)}")
    logger.info(
        f"  Date range: {pd.to_datetime(df['start_time'], unit='s').min().date()} to {pd.to_datetime(df['start_time'], unit='s').max().date()}"
    )

    logger.info(f"\n🎯 Outcome")
    logger.info(f"  Radiant wins: {df['radiant_win'].sum()} ({df['radiant_win'].mean():.1%})")
    logger.info(f"  Dire wins: {(1-df['radiant_win']).sum()} ({(1-df['radiant_win']).mean():.1%})")

    logger.info(f"\n⏱️  Duration")
    logger.info(f"  Min: {df['duration'].min()/60:.1f} minutes")
    logger.info(f"  Max: {df['duration'].max()/60:.1f} minutes")
    logger.info(f"  Mean: {df['duration'].mean()/60:.1f} minutes")
    logger.info(f"  Median: {df['duration'].median()/60:.1f} minutes")

    if "skill" in df.columns:
        logger.info(f"\n🎮 Skill Distribution")
        skill_dist = df["skill"].value_counts().sort_index()
        skill_names = {1: "Normal", 2: "High", 3: "Very High"}
        for skill_id, count in skill_dist.items():
            name = skill_names.get(skill_id, f"Skill {skill_id}")
            logger.info(f"  {name}: {count} ({count/len(df):.1%})")

    if "avg_rank_tier" in df.columns:
        logger.info(f"\n🎖️  Rank Tier")
        logger.info(f"  Average rank: {df['avg_rank_tier'].mean():.1f}")
        logger.info(f"  Min rank: {df['avg_rank_tier'].min():.1f}")
        logger.info(f"  Max rank: {df['avg_rank_tier'].max():.1f}")

    if "radiant_team" in df.columns:
        logger.info(f"\n👥 Team Composition")
        valid_teams = df[df["radiant_team"].notna()]
        logger.info(f"  Matches with team data: {len(valid_teams)}")

    if "game_mode" in df.columns:
        logger.info(f"\n🎮 Game Modes")
        mode_dist = df["game_mode"].value_counts().head(5)
        for mode, count in mode_dist.items():
            logger.info(f"  Mode {mode}: {count}")

    logger.info(f"\n💾 Data Quality")
    missing_pct = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
    if len(missing_pct[missing_pct > 0]) > 0:
        logger.info(f"  Columns with missing data:")
        for col, pct in missing_pct[missing_pct > 0].items():
            logger.info(f"    {col}: {pct:.1f}%")
    else:
        logger.info(f"  ✓ No missing data!")


def main():
    """Main execution"""

    logger.info("\n\n")
    logger.info("╔" + "=" * 68 + "╗")
    logger.info("║" + " " * 68 + "║")
    logger.info("║" + "  DOTA 2 TRAINING DATA COLLECTION".center(68) + "║")
    logger.info("║" + "  Download 1000 matches from OpenDota API".center(68) + "║")
    logger.info("║" + " " * 68 + "║")
    logger.info("╚" + "=" * 68 + "╝")

    try:
        parser = argparse.ArgumentParser(description="Collect OpenDota training data")
        parser.add_argument(
            "--enrich-existing",
            action="store_true",
            help="enrich existing match summaries with full match details",
        )
        args = parser.parse_args()

        if args.enrich_existing:
            summary_path = Path("./data/processed/dota2_training_dataset_1000.parquet")
            if not summary_path.exists():
                logger.error("Existing summary dataset not found: %s", summary_path)
                return False
            raw_df = pd.read_parquet(summary_path)
            logger.info("Loaded %s existing match summaries", len(raw_df))
        else:
            logger.info("\n📥 STEP 1: Fetching matches from OpenDota API...")
            raw_df = fetch_matches_dataset(num_matches=1000, batch_size=100)

        if len(raw_df) == 0:
            logger.error("✗ No matches fetched. Exiting.")
            return False

        # Step 2: Clean data
        logger.info("\n🧹 STEP 2: Cleaning and processing data...")
        detailed_df = enrich_with_match_details(raw_df)
        clean_df = clean_and_process_dataset(detailed_df)

        if len(clean_df) == 0:
            logger.error("✗ No valid matches after cleaning. Exiting.")
            return False

        # Step 3: Save dataset
        logger.info("\n💾 STEP 3: Saving dataset...")
        output_file = "./data/processed/dota2_training_dataset_detailed"
        saved_path = save_dataset(clean_df, output_file)

        # Step 4: Display statistics
        logger.info("\n📈 STEP 4: Dataset analysis...")
        display_dataset_stats(clean_df)

        # Final summary
        logger.info("\n" + "=" * 70)
        logger.info("✅ DATA COLLECTION COMPLETE!")
        logger.info("=" * 70)
        logger.info(f"\n✓ Successfully collected {len(clean_df)} training samples")
        logger.info(f"✓ Saved to: {saved_path}")
        logger.info(f"✓ Ready for feature engineering and model training!")
        logger.info("\n📖 Next step: python -m src.models.train\n")

        return True

    except Exception as e:
        logger.error(f"\n✗ Error during data collection: {e}", exc_info=True)
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
