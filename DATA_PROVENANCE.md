# Data provenance and responsible use

Dota2Pred source code does not include its local training pool. The collector
retrieves public ranked match records from the OpenDota API and stores them in
the user's local `data/` directory. Users are responsible for complying with
OpenDota's terms, rate limits, and any applicable privacy or data-protection rules.

The public repository contains only synthetic examples. It must not contain raw
Steam profiles, friend lists, account identifiers, API responses, or derived
training datasets. The project sends `Content-Signal: search=yes, ai-train=no,
use=reference` on OpenDota requests and does not scrape DOTABUFF for training data.

Model artifacts are generated locally and are excluded from Git. Public releases
should provide model files separately with the SHA-256 checksums recorded in
`artifacts/model-manifest.json`, together with the source patch, cutoff policy,
feature schema, evaluation split, and leakage warning.

The current completed-match comparison artifacts use final state and are not
valid pre-match or live forecasting benchmarks. Leakage-safe minute snapshots
are built with `prepare_fixed_snapshots.py`.
