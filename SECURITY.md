# Security policy

## Reporting a vulnerability

Do not open a public issue for a credential leak or exploitable vulnerability.
Use GitHub's private vulnerability reporting feature after the repository is
published. Until then, contact the repository owner privately.

Include affected versions, reproduction steps, impact, and any suggested fix.
Please allow maintainers reasonable time to investigate before disclosure.

## Secrets and user data

- Keep OpenDota and Steam API keys in environment variables or an untracked
  `.streamlit/secrets.toml` file.
- Never commit `.env`, raw match collections, Steam friend data, databases, or logs.
- Steam authentication uses OpenID; the application must never request or store a
  Steam password.
- Treat pickled model artifacts as executable content. Load them only from a
  trusted project release whose SHA-256 checksum matches `artifacts/model-manifest.json`.
