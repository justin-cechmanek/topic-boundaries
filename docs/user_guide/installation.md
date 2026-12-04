# Installation

## Requirements

- Python 3.10 or newer
- Redis Stack with RediSearch and vector indexing

From the repository root, install the package and start the included Redis service:

```bash
pip install -e ".[dev]"
docker compose up -d
```

The default connection is `redis://localhost:6379/0`. You can change `redis_url` in `config.yml` or set `REDIS_URL` in your shell. The environment variable takes precedence.

## Optional features

```bash
pip install -e ".[corpus]"  # PDF loading with pypdf
pip install -e ".[viz]"     # Plotly, Matplotlib, and UMAP visualization
```

The base install includes sentence-transformers for the `embedding_model`
convenience argument. Its model weights may download on first use. If you
already have vectors, set each `Datapoint.vector` and omit the embedding options.

## View this documentation

The latest documentation is at https://justin-cechmanek.github.io/topic-boundaries-docs/.
