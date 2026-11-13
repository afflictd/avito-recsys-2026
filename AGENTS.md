# Working agreement

The lead agent owns integration, packaging, CLI, shared I/O, metrics, and Git operations.
Other agents edit only assigned files. Do not commit, push, install dependencies, download
the full dataset, or start real training without coordination. Never overwrite another
agent's work. Keep competition data, credentials, checkpoints, and predictions out of Git.

Read docs/contracts.md before implementation. Each direction must run on CPU for a tiny
synthetic smoke test; heavy real training belongs on Kaggle T4 x2. Do not present synthetic
quality as competition quality. Validation is the official temporal val, not a random row split.
