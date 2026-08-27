# Contributing

Thank you for helping improve Dota2Pred.

## Development setup

1. Install Python 3.11, 3.12, or 3.13.
2. Create and activate a virtual environment.
3. Run `python -m pip install -r requirements-dev.txt`.
4. Run `python -m pytest -q` before opening a pull request.

Do not commit API keys, Steam identifiers, raw match collections, processed
datasets, trained model binaries, local databases, logs, or virtual environments.
Use the synthetic fixtures under `data/examples/` and `tests/` in public changes.

## Pull requests

- Keep collection, training, and serving behavior separate.
- Add tests for behavior changes.
- Preserve chronological evaluation and snapshot leakage safeguards.
- Document new environment variables in `.env.example`.
- Report accuracy, AUC, Brier score, and log loss on the same held-out split.
- Clearly label results produced from final-match features as non-forecasting metrics.

By contributing, you agree that your contribution is licensed under the MIT License.
