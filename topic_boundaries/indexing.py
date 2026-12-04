from __future__ import annotations

from typing import Any

import numpy as np
from redisvl.index import SearchIndex
from redisvl.redis.utils import array_to_buffer, buffer_to_array

from topic_boundaries.documents import Datapoint


def open_index(schema_path_str: str | None, redis_url: str, vector_dim: int) -> SearchIndex:
    from pathlib import Path

    from topic_boundaries.schema_builder import load_schema_for_dims

    schema_path = Path(__file__).resolve().parent / "schema.yml"
    if schema_path_str:
        schema_path = Path(schema_path_str)
    schema = load_schema_for_dims(schema_path, vector_dim)
    return SearchIndex(schema, redis_url=redis_url)


def records_for_redis(
    doc_ids: list[str],
    bodies: list[str],
    embeddings: np.ndarray,
    cluster_labels: np.ndarray,
    *,
    dtype: str = "float32",
) -> list[dict[str, Any]]:
    if dtype.lower() in ("int8", "uint8"):
        limits = np.iinfo(dtype.lower())
        if ((embeddings < limits.min) | (embeddings > limits.max)).any():
            raise ValueError(f"Vector values are outside the range of {dtype}.")
    out: list[dict[str, Any]] = []
    for i in range(len(doc_ids)):
        with np.errstate(over="ignore", invalid="ignore"):
            vector = array_to_buffer(embeddings[i].tolist(), dtype=dtype)
        if not np.isfinite(buffer_to_array(vector, dtype=dtype)).all():
            raise ValueError(f"Expected finite vectors after conversion to {dtype}.")
        out.append(
            {
                "doc_id": doc_ids[i],
                "body": bodies[i],
                "cluster_id": str(int(cluster_labels[i])),
                "embedding": vector,
            }
        )
    return out


def create_and_load(
    index: SearchIndex,
    records: list[dict[str, Any]],
    *,
    overwrite: bool,
    drop_keys: bool,
    id_field: str = "doc_id",
    batch_size: int = 100,
) -> None:
    """Load records only when an existing index has compatible storage and vectors."""
    if not overwrite and index.exists():
        existing = SearchIndex.from_existing(index.name, redis_client=index.client)
        requested_vector = index.schema.fields["embedding"].attrs
        stored_vector = existing.schema.fields["embedding"].attrs
        if (
            any(
                getattr(requested_vector, attr) != getattr(stored_vector, attr)
                for attr in ("dims", "datatype", "distance_metric")
            )
            or index.schema.index.prefix != existing.schema.index.prefix
            or index.schema.index.storage_type != existing.schema.index.storage_type
        ):
            raise ValueError("Existing index schema does not match the requested schema.")
    index.create(overwrite=overwrite, drop=drop_keys)
    index.load(records, id_field=id_field, batch_size=batch_size)


def index_clustered_datapoints(
    datapoints: list[Datapoint],
    vectors: np.ndarray,
    labels: np.ndarray,
    *,
    redis_url: str,
    overwrite_index: bool,
    schema_path: str | None = None,
) -> SearchIndex:
    """Load aligned datapoints, vectors, and labels into a RedisVL index.

    Returns a connected ``SearchIndex``. ``schema_path`` selects a custom
    schema; its ``embedding`` field dimensions are set from ``vectors`` and
    its datatype controls record and query encoding.
    ``overwrite_index=True`` replaces the index and its stored documents.
    Otherwise an existing index must match the requested vector dimensions,
    datatype, distance metric, key prefix, and storage type. Mismatches raise
    ``ValueError`` before any records are written.
    Invalid IDs, vectors, or labels raise ``ValueError`` before connecting.
    """
    if (
        vectors.ndim != 2
        or labels.ndim != 1
        or not len(datapoints)
        or len(datapoints) != len(vectors)
        or len(datapoints) != len(labels)
        or vectors.shape[1] == 0
    ):
        raise ValueError("Expected nonempty, aligned datapoints, 2-D vectors, and 1-D labels.")
    doc_ids = [d.doc_id for d in datapoints]
    if (
        any(not isinstance(doc_id, str) or not doc_id.strip() for doc_id in doc_ids)
        or len(set(doc_ids)) != len(doc_ids)
    ):
        raise ValueError("Expected unique, nonempty doc_ids before indexing.")
    if not (
        np.issubdtype(vectors.dtype, np.floating)
        or np.issubdtype(vectors.dtype, np.integer)
        or vectors.dtype.name == "bfloat16"
    ) or not np.isfinite(vectors).all():
        raise ValueError("Expected finite numeric vectors before indexing.")
    if not np.issubdtype(labels.dtype, np.integer) or (labels < 0).any():
        raise ValueError("Expected nonnegative integer cluster labels before indexing.")
    if any(not isinstance(d.body, str) for d in datapoints):
        raise ValueError("Expected string document bodies before indexing.")
    index = open_index(schema_path, redis_url, int(vectors.shape[1]))
    records = records_for_redis(
        doc_ids,
        [d.body for d in datapoints],
        vectors,
        labels,
        dtype=index.schema.fields["embedding"].attrs.datatype.value,
    )
    create_and_load(index, records, overwrite=overwrite_index, drop_keys=overwrite_index)
    return index
