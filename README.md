# Dota2Pred

Dota2Pred collects ranked Dota 2 matches from [OpenDota](https://www.opendota.com/),
builds leakage-aware machine-learning features, compares XGBoost, Random Forest,
and a calibrated soft-voting hybrid, and serves predictions through FastAPI and
a Streamlit dashboard.

Only ranked lobbies (`lobby_type == 7`) enter the match dataset, training
pipeline, API live-game results, and dashboard.

![Dota2Pred Steam and guest sign-in](docs/images/dashboard-sign-in.png)

> [!WARNING]
> Completed-match models use final-state features and are not validated live
> forecasts. The dashboard labels these probabilities experimental. Use the
> minute-10, minute-20, and minute-30 snapshot datasets for forecasting work.

## Architecture

```text
OpenDota API -> ranked collector -> local raw/processed data -> feature engineering
                                                              |
                                                              v
Dashboard/API <- versioned model artifact <- chronological evaluation and calibration
```

## Separate workflow

The three stages are deliberately independent:

1. `collect_patch_data.py` only downloads ranked data and writes checkpoints.
2. `python -m src.models.train` only reads data already on disk and trains a model.
3. `python -m streamlit run streamlit_app.py` only loads the latest trained model and serves the UI.

Training never calls OpenDota. You can stop collection after any number of
successfully stored matches, train that snapshot, and then run the dashboard.

## Requirements

- Python 3.11, 3.12, or 3.13
- Internet access for OpenDota collection and live games
- A trained model for predictions (collection and live-game viewing work without one)

## Quick start

### 1. Create the environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Contributors should install `requirements-dev.txt` instead. Runtime and
development dependencies are pinned, and CI validates Python 3.11 and 3.13.

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Validate the installation

```powershell
python setup_check.py
python -m pytest -q
```

The test suite and synthetic example under `data/examples/` do not require a
live OpenDota connection. `setup_check.py`
also tests OpenDota connectivity, so its final API check can fail while offline,
behind a firewall, or while the current IP is rate-limited even when the local
installation is otherwise valid.

### 3. Collect ranked match data

Start the resumable collector using the safe unauthenticated rate:

```powershell
python collect_patch_data.py `
  --workers 4 `
  --requests-per-minute 50 `
  --target-bytes 2000000000 `
  --watch
```

On macOS or Linux, use the same command on one line or replace PowerShell's
backticks with `\` line continuations.

The collector:

- downloads only ranked lobbies (`lobby_type == 7`);
- stores each patch separately under `data/raw/patch_<id>_<name>/`;
- writes detailed matches to rotating JSONL files;
- adds inferred `role_label`, `role_confidence`, and `role_source` fields to
  every player record;
- saves progress in `manifest.json` after every handled match;
- resumes from the last discovery cursor after interruption;
- retries rate limits, network failures, and OpenDota 5xx errors;
- skips persistently unavailable matches instead of terminating; and
- exits cleanly and saves its checkpoint after one `Ctrl+C`.

The default target is 2,000,000,000 bytes (2 GB decimal). Use `--max-matches N` for a short test
run. Use `--min-rank-tier 60` to require a particular average rank tier in
addition to the ranked-lobby rule. Resume a partition with the same rank-tier
filter used when it was created.

#### OpenDota rate limits

Without `OPENDOTA_API_KEY`, the collector defaults to 50 requests per minute and
rejects higher values. A `429 Too Many Requests` response can also mean the
public IP's daily quota is exhausted; lowering the per-minute rate cannot restore
an already exhausted daily quota.

To use the rate allowed by your OpenDota plan, set a key before starting:

```powershell
$env:OPENDOTA_API_KEY = "your-key"
python collect_patch_data.py --workers 8 --requests-per-minute 240 --watch
```

Never commit an API key to this repository.

If you have multiple keys, provide them as a comma-separated environment value;
the collector distributes requests round-robin while retaining one shared rate
limit across all workers:

```powershell
$env:OPENDOTA_API_KEYS = "key-one,key-two"
python collect_patch_data.py --workers 8 --requests-per-minute 240 --watch
```

### 4. Prepare a completed patch dataset

After a partition reaches its byte target and its manifest status is `complete`,
convert it to ranked-only Parquet:

```powershell
python prepare_patch_data.py data/raw/patch_60_7.41
```

Replace the example directory with the partition printed by the collector. The
result is written to:

```text
data/processed/<patch-directory>/matches_detailed.parquet
```

Do not combine different patch IDs into one training dataset. Discovery Parquet
files under the raw partition are immutable selection metadata and may describe
both accepted and rejected matches; detailed JSONL and processed datasets are
ranked-only.

### 5. Train the model

```powershell
python -m src.models.train
```

Stop the collector cleanly with `Ctrl+C` before training so its current
checkpoint is fully settled. Training first looks for prepared Parquet datasets.
If none exists, it loads the newest ranked raw patch directly, including an
incomplete partition with any amount of collected data. It never downloads data
or calls OpenDota.

Training uses chronological train, validation, and test splits. The XGBoost
trainer writes `models/dota2_xgboost_model_latest.pkl`; the comparison command
also writes current Random Forest and Hybrid artifacts.

Player features are available both by API slot and by inferred position:
`carry`, `mid`, `offlane`, `support`, and `hard_support`. OpenDota lane evidence
is preferred; missing roles use farm and support activity with lower confidence.
Final-match inference is explicitly marked `final_performance`. Live and snapshot
predictions use only observations available at that timestamp and are marked
`snapshot_performance` to prevent accidental future-data leakage.

Draft identity is retained for hero names and images but raw numeric hero IDs are
not model inputs. The training split builds patch-aware, Bayesian-smoothed hero
win-rate, ally-synergy, and enemy-counter tables from the project's ranked
OpenDota matches. Training rows use leave-one-out draft values; validation and
test rows use statistics learned only from the chronological training split.
These draft statistics are saved inside each model for consistent live inference.

DOTABUFF can be used as a human-readable reference for interpreting counters,
but its published `Content-Signal: ai-train=no` means DOTABUFF content is not
collected or used to train this project's models.

To benchmark XGBoost, Random Forest, and their 50/50 soft-voting hybrid on the
exact same chronological split, run:

```powershell
python -m src.models.compare_models
```

This writes all three comparison artifacts, their standardized `latest`
artifacts, and a JSON metrics report under `models/`.

#### Check the accuracy of all models

Run the comparison command whenever the dataset or feature engineering changes:

```powershell
python -m src.models.compare_models
```

The command trains XGBoost and Random Forest using the same chronological split,
calibrates them on validation-only data, and averages their probabilities for
the hybrid. The newest 15% of matches is held out as the test set, so all three
models are scored against identical, previously unseen rows. Validation data
used for early stopping and probability calibration is separate from the test
set.

The complete results are printed to the terminal and saved as a timestamped
`models/model_comparison_*.json` report. In PowerShell, display the newest saved
report with:

```powershell
$report = Get-ChildItem models/model_comparison_*.json |
  Sort-Object LastWriteTime |
  Select-Object -Last 1
Get-Content $report.FullName
```

Interpret the metrics as follows:

- `accuracy`: fraction of winners predicted correctly; higher is better.
- `auc`: ability to rank Radiant wins above Dire wins across thresholds; higher
  is better.
- `log_loss`: confidence-sensitive probability error; lower is better.
- `brier_score`: mean squared probability error; lower is better.
- `precision`, `recall`, and `f1`: Radiant-win classification quality; higher is
  better.
- `training_seconds`: fit, calibration, and evaluation time; lower is faster.

Do not choose a model from accuracy alone. Prefer a model that performs well on
AUC and accuracy while keeping log loss and Brier score low. The current detailed
match features include final building, gold, XP, and kill information, so their
scores measure post-match classification and are not valid estimates of pre-match
prediction accuracy. Use leakage-safe draft or timestamped snapshot features
before making a production model decision.

### 6. Run the dashboard

```powershell
python -m streamlit run streamlit_app.py
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501). The Streamlit dashboard
shows collection progress, selectable ranked live-game predictions, saved model
comparisons, and feature importance. Live games refresh every 60 seconds.
Predictions remain pending until a trained model, complete five-hero drafts, and
live match state are available. The dashboard loads
`models/dota2_xgboost_model_latest.pkl`; it does not collect training data or
train a model. Choose **Continue as guest** to use public live predictions and
model views without credentials. Guest navigation does not include **My matches**
or **Friends**.

#### Steam sign-in and friend games

The initial page uses Steam OpenID, so users authenticate on Steam and the
dashboard receives only the verified public SteamID64. The app never requests a
Steam username or password.

Create a Steam Web API key at [steamcommunity.com/dev/apikey](https://steamcommunity.com/dev/apikey),
then configure the key and the exact public URL users open in their browser:

```powershell
$env:STEAM_WEB_API_KEY = "your-server-side-key"
$env:DASHBOARD_PUBLIC_URL = "http://localhost:8501"
python -m streamlit run streamlit_app.py
```

For a deployed dashboard, set `DASHBOARD_PUBLIC_URL` to its public HTTPS URL.
Never commit the Steam Web API key; `.streamlit/secrets.toml` is ignored. The key
is required for Steam profile summaries and friends, but not for OpenID sign-in.

After sign-in:

- **My matches** shows public recent OpenDota matches and checks whether the
  signed-in account appears in an exposed live game.
- **Friends** shows visible friends currently playing Dota 2 and links any live
  OpenDota match that exposes their account ID to the prediction model.
- Private Steam friend lists are respected and reported as unavailable.
- Steam may show a user playing Dota 2 before OpenDota exposes their live match,
  complete draft, or account IDs; prediction remains pending in that case.

#### Live prediction inputs

The OpenDota live endpoint exposes team state at the match level. Dota2Pred uses
`radiant_lead`, `radiant_score`, and `dire_score` and leaves a prediction pending
when that state or either five-hero draft is absent. It does not silently replace
required live state with zero. Current live probabilities remain experimental
until dedicated minute-checkpoint artifacts are trained and deployed.

Optional dashboard configuration:

```powershell
$env:STREAMLIT_SERVER_ADDRESS = "127.0.0.1"
$env:STREAMLIT_SERVER_PORT = "8501"
python -m streamlit run streamlit_app.py
```

## Run the prediction API

```powershell
python -m src.api.prediction_api
```

- API: [http://127.0.0.1:8000](http://127.0.0.1:8000)
- Interactive docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

Main endpoints:

- `GET /health` — service and model status
- `POST /predict` — prediction from five unique hero IDs per team
- `GET /live-games` — current ranked live games
- `GET /heroes` — hero reference data
- `GET /feature-importance` — trained-model feature importance

Example request body for `POST /predict`:

```json
{
  "radiant_heroes": [1, 2, 3, 4, 5],
  "dire_heroes": [10, 11, 12, 13, 14],
  "game_duration_minutes": 25.5
}
```

## Docker

```powershell
docker compose up --build
```

The API uses port 8000 and the dashboard uses port 8501. The `data/` and
`models/` directories are mounted into both containers.

The `.dockerignore` file excludes local datasets, model binaries, credentials,
virtual environments, tests, caches, and logs from the image build context. The
runtime volumes make local `data/` and `models/` available without baking them
into an image.

## Data and model artifacts

Raw data, processed datasets, databases, logs, Steam account data, and trained
model binaries are intentionally excluded from Git. The repository includes a
small synthetic live-game fixture at `data/examples/sample_live_games.json`.

Distribute trusted model binaries through GitHub Releases or another artifact
store—not regular Git history. Before publishing a release, regenerate the
tracked checksum and metrics manifest:

```powershell
python scripts/build_artifact_manifest.py
```

Consumers should verify each downloaded model's SHA-256 value against
`artifacts/model-manifest.json`. Pickle files can execute code while loading;
never load an artifact from an untrusted source.

## Other dataset workflows

Fetch and clean a smaller ranked OpenDota training dataset:

```powershell
python fetch_training_data.py
```

Enrich an existing summary dataset with match details:

```powershell
python fetch_training_data.py --enrich-existing
```

Convert normalized Kaggle/OpenDota CSV tables (the source must include
`lobby_type`):

```powershell
python prepare_historical_data.py
```

Build ranked-only, leakage-safe minute snapshots:

```powershell
python prepare_snapshot_data.py
```

For fixed minute-10, minute-20, and minute-30 datasets from the project's own
parsed OpenDota pool, run:

```powershell
python prepare_fixed_snapshots.py
```

This writes `minute_10.parquet`, `minute_20.parquet`, `minute_30.parquet`, and
an audit manifest under `data/processed/fixed_snapshots/`. A match is included
only when all ten players have an exact timeline value at the requested minute
and the match was still active. The builder uses timestamped gold, XP, last
hits, denies, kills, wards, buybacks, buildings, and Roshan events. It excludes
final duration, final GPM/XPM, final items, final building bitmasks, and parsed
fields without timestamp guarantees.

## Troubleshooting

### HTTP 429

The collector automatically backs off. If the response header
`X-Rate-Limit-Remaining-Day` is zero or negative, wait for the daily quota to
reset or configure a valid OpenDota API key.

### HTTP 500–599 for a match

The collector retries the match with bounded delays. A persistently unavailable
match is counted in `failed_details` and skipped; the collection continues.

### Stop and resume

Press `Ctrl+C` once. The collector cancels queued work, writes `manifest.json`,
and exits. Run the same collection command to resume.

## Project layout

```text
collect_patch_data.py       ranked, resumable patch collector
filter_ranked_partition.py  migration tool for legacy mixed raw data
prepare_patch_data.py       raw JSONL to ranked patch Parquet
setup_check.py              environment and dependency validation
config/                     application configuration
data/raw/                   patch partitions and checkpoints
data/processed/             prepared training datasets
models/                     trained model artifacts
artifacts/                  tracked model checksums and evaluation metadata
data/examples/              synthetic public fixtures only
docs/images/                project screenshots
src/api/                    FastAPI prediction service
src/dashboard/              Streamlit dashboard
src/data/                   OpenDota client and ranked-match rules
src/models/                 feature engineering and training
tests/                      automated tests
```

## Notes

Predictions are probabilistic and depend on the quality, size, and recency of
the training data. Respect OpenDota's service limits and terms when collecting
data. See [DATA_PROVENANCE.md](DATA_PROVENANCE.md) for data-handling boundaries,
[SECURITY.md](SECURITY.md) for vulnerability reporting, and
[CONTRIBUTING.md](CONTRIBUTING.md) for development expectations. Source code is
available under the [MIT License](LICENSE).
# Dota2Pred
