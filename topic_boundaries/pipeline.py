from __future__ import annotations

import numpy as np
from redisvl.utils.vectorize import BaseVectorizer

from topic_boundaries.clustering import cluster_embeddings
from topic_boundaries.config import DEFAULT_EMBED_BATCH_SIZE
from topic_boundaries.documents import Datapoint


def embed_and_cluster_datapoints(
    datapoints: list[Datapoint],
    *,
    n_clusters: int,
    embedding_model: str | None = None,
    vectorizer: BaseVectorizer | None = None,
    embed_batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
    kmeans_random_state: int = 42,
    kmeans_n_init: int | str = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(vectors, labels, centroids)`` without connecting to Redis.

    Set every ``Datapoint.vector`` to use existing vectors, or supply a RedisVL
    ``vectorizer`` or ``embedding_model`` to embed text. These inputs are
    mutually exclusive. Model-name embeddings are normalized FLOAT32 vectors;
    supplied vectors and vectorizer results retain their numeric values.
    The arrays have shapes ``(n, d)``, ``(n,)``, and ``(n_clusters, d)``.
    Invalid or incomplete vectors raise ``ValueError``. K-means leaving a
    cluster empty raises ``RuntimeError``.
    """
    if not datapoints:
        raise ValueError("Expected at least one datapoint.")
    has_vectors = any(d.vector is not None for d in datapoints)
    if vectorizer is not None and embedding_model is not None:
        raise ValueError("Provide either vectorizer or embedding_model, not both.")
    if has_vectors and (vectorizer is not None or embedding_model is not None):
        raise ValueError("Provide only one of datapoint vectors, vectorizer, or embedding_model.")
    if has_vectors:
        if any(d.vector is None for d in datapoints):
            raise ValueError("Set Datapoint.vector for every point when using precomputed vectors.")
        try:
            vectors = np.asarray([d.vector for d in datapoints])
        except ValueError as exc:
            raise ValueError("Precomputed vectors have inconsistent shapes.") from exc
    elif vectorizer is not None:
        vectors = np.asarray(vectorizer.embed_many(
            [d.body for d in datapoints], batch_size=embed_batch_size,
        ))
    elif embedding_model is not None:
        from redisvl.utils.vectorize import HFTextVectorizer

        vectors = np.asarray(HFTextVectorizer(model=embedding_model).embed_many(
            [d.body for d in datapoints], batch_size=embed_batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(datapoints) > embed_batch_size,
        ), dtype=np.float32)
    else:
        raise ValueError("Provide datapoint vectors, a vectorizer, or an embedding_model.")
    if vectors.ndim != 2 or vectors.shape[0] != len(datapoints) or vectors.shape[1] == 0:
        raise ValueError("Expected a nonempty 2-D vector matrix aligned with datapoints.")
    if not (
        np.issubdtype(vectors.dtype, np.floating)
        or np.issubdtype(vectors.dtype, np.integer)
        or vectors.dtype.name == "bfloat16"
    ) or not np.isfinite(vectors).all():
        raise ValueError("Expected finite numeric vectors before clustering.")
    labels, centroids = cluster_embeddings(
        vectors,
        n_clusters,
        random_state=kmeans_random_state,
        n_init=kmeans_n_init,
    )
    counts = np.bincount(labels, minlength=n_clusters)
    if (counts == 0).any():
        raise RuntimeError(
            "Some clusters are empty; decrease n_clusters or increase dataset size."
        )
    return vectors, labels, centroids
