"""Shared fixtures. Redis fixtures build a real index and skip when Redis is down.

No mocks: the query tests run against a live Redis Stack (see docker-compose.yml).
Synthetic low-dim unit vectors keep assertions deterministic without an embedder.
"""

from __future__ import annotations

import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
import yaml

from topic_boundaries.indexing import create_and_load, open_index, records_for_redis

DIM = 8  # small dim for hand-built vectors; open_index overrides schema.yml dims


def _load_env() -> None:
    """Load trusted local .env values without overriding exported variables."""
    env_file = Path(__file__).resolve().parents[1] / ".env"
    if env_file.is_file():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


_load_env()


def vec(*components: float) -> np.ndarray:
    """Unit-normalized float32 vector, zero-padded to DIM."""
    v = np.zeros(DIM, dtype=np.float32)
    v[: len(components)] = components
    n = np.linalg.norm(v)
    return (v / n).astype(np.float32) if n else v


@pytest.fixture
def redis_url() -> str:
    return os.environ.get("TEST_REDIS_URL", "redis://localhost:6379/0")


def write_schema(tmp_path, datatype="float32", metric="cosine"):
    bundled = Path(__file__).resolve().parents[1] / "topic_boundaries" / "schema.yml"
    raw = yaml.safe_load(bundled.read_text())
    name = f"test_vectors_{uuid4().hex}"
    raw["index"].update(name=name, prefix=f"{name}:")
    field = next(field for field in raw["fields"] if field["name"] == "embedding")
    field["attrs"].update(datatype=datatype, distance_metric=metric)
    path = tmp_path / f"{name}.yml"
    path.write_text(yaml.safe_dump(raw))
    return path


@pytest.fixture
def schema_path(tmp_path):
    return str(write_schema(tmp_path))


def make_index(redis_url, doc_ids, bodies, vectors, cluster_labels, *, schema_path, dim: int = DIM):
    """Load the caller's schema on a disposable Redis instance."""
    redis = pytest.importorskip("redis")
    try:
        redis.from_url(redis_url).ping()
    except Exception:
        pytest.skip("Redis Stack not reachable")

    vectors = np.asarray(vectors)
    index = open_index(schema_path, redis_url, dim)
    records = records_for_redis(
        list(doc_ids), list(bodies), vectors, np.asarray(cluster_labels),
        dtype=index.schema.fields["embedding"].attrs.datatype.value,
    )
    create_and_load(index, records, overwrite=True, drop_keys=True)
    return index


# Known geometry: dims 0,1,2 used. Cluster 0 spreads from the x-axis; cluster 1
# sits near z with one doc pulled toward x for the cross-boundary test.
X_CENTROID = vec(1.0, 0.0, 0.0).tolist()  # full DIM-length, along the x-axis

CORPUS = {
    # doc_id, body, cluster, vector
    "c0_near": (0, vec(1.0, 0.0, 0.0)),   # nearest to X within cluster 0
    "c0_mid": (0, vec(0.7, 0.7, 0.0)),    # ~45 deg
    "c0_far": (0, vec(0.0, 1.0, 0.0)),    # 90 deg -> farthest in cluster 0
    "c1_z": (1, vec(0.0, 0.0, 1.0)),      # z-axis
    "c1_nearx": (1, vec(0.9, 0.0, 0.436)),  # cluster 1 doc closest to X
}


@pytest.fixture
def loaded_corpus(redis_url, schema_path):
    """A real index loaded with CORPUS; returns (index, X_centroid)."""
    doc_ids = list(CORPUS)
    labels = [CORPUS[d][0] for d in doc_ids]
    vectors = np.stack([CORPUS[d][1] for d in doc_ids])
    bodies = [f"body of {d}" for d in doc_ids]
    index = make_index(redis_url, doc_ids, bodies, vectors, labels, schema_path=schema_path)
    try:
        yield index, list(X_CENTROID)
    finally:
        index.delete(drop=True)
