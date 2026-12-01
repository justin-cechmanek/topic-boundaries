from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
import redis
import yaml
from ml_dtypes import bfloat16
from redisvl.redis.utils import buffer_to_array

from topic_boundaries import Datapoint, index_clustered_datapoints, nearest_to_centroid
from topic_boundaries.cross_boundary.boundaries import nearest_outside_cluster
from topic_boundaries.indexing import records_for_redis
from topic_boundaries.max_distance_sort.boundaries import furthest_from_centroid
from topic_boundaries.schema_builder import load_schema_for_dims

DATATYPES = ["float16", "bfloat16", "float32", "float64", "int8", "uint8"]


@pytest.fixture
def live_redis_url(redis_url):
    try:
        redis.from_url(redis_url).ping()
    except redis.RedisError:
        pytest.skip("Redis with Search not reachable")
    return redis_url


def write_schema(tmp_path, datatype, metric="cosine"):
    bundled = Path(__file__).resolve().parents[1] / "topic_boundaries" / "schema.yml"
    raw = yaml.safe_load(bundled.read_text())
    name = f"test_vectors_{uuid4().hex}"
    raw["index"].update(name=name, prefix=f"{name}:")
    field = next(field for field in raw["fields"] if field["name"] == "embedding")
    field["attrs"].update(datatype=datatype, distance_metric=metric)
    path = tmp_path / "schema.yml"
    path.write_text(yaml.safe_dump(raw))
    return path


@pytest.mark.parametrize("datatype", DATATYPES + [dtype.upper() for dtype in DATATYPES])
def test_schema_preserves_vector_datatype(tmp_path, datatype):
    schema = load_schema_for_dims(write_schema(tmp_path, datatype), 2)
    assert schema.fields["embedding"].attrs.datatype.value == datatype.upper()
    assert schema.fields["embedding"].attrs.dims == 2


@pytest.mark.parametrize("datatype", DATATYPES)
def test_records_use_requested_datatype(datatype):
    values = [1, 2] if datatype in ("int8", "uint8") else [1.5, 2.25]
    records = records_for_redis(["a"], ["body"], np.array([values]), np.array([0]), dtype=datatype)
    width = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8, "int8": 1, "uint8": 1}
    assert len(records[0]["embedding"]) == 2 * width[datatype]
    assert buffer_to_array(records[0]["embedding"], dtype=datatype) == values


def test_invalid_schema_datatype_is_rejected_before_connecting(tmp_path):
    with pytest.raises(ValueError, match="datatype"):
        index_clustered_datapoints(
            [Datapoint("a")], np.array([[1, 0]]), np.array([0]),
            redis_url="redis://127.0.0.1:1/0", overwrite_index=True,
            schema_path=str(write_schema(tmp_path, "invalid")),
        )


@pytest.mark.parametrize("datatype, value", [
    ("float16", 1e10), ("bfloat16", 1e39), ("float32", 1e39),
    ("int8", 128), ("int8", -129), ("uint8", -1), ("uint8", 256),
])
def test_unrepresentable_vectors_are_rejected_before_connecting(tmp_path, datatype, value):
    with pytest.raises(ValueError, match="range|finite"):
        index_clustered_datapoints(
            [Datapoint("a")], np.array([[value, 0]]), np.array([0]),
            redis_url="redis://127.0.0.1:1/0", overwrite_index=True,
            schema_path=str(write_schema(tmp_path, datatype)),
        )


@pytest.mark.integration
def test_conversion_overflow_preserves_existing_documents(live_redis_url, tmp_path):
    path = write_schema(tmp_path, "float16")
    index = index_clustered_datapoints(
        [Datapoint("a", body="original")], np.array([[1, 0]]), np.array([0]),
        redis_url=live_redis_url, overwrite_index=True, schema_path=str(path),
    )
    try:
        before = index.client.hgetall(index.key("a"))
        with pytest.raises(ValueError, match="finite"):
            index_clustered_datapoints(
                [Datapoint("a", body="replacement")], np.array([[1e10, 0]]), np.array([0]),
                redis_url=live_redis_url, overwrite_index=True, schema_path=str(path),
            )
        assert index.exists()
        assert index.client.hgetall(index.key("a")) == before
    finally:
        index.delete(drop=True)


@pytest.mark.integration
@pytest.mark.parametrize("datatype", DATATYPES)
@pytest.mark.parametrize("metric", ["cosine", "l2"])
def test_index_and_queries_use_schema_datatype(live_redis_url, tmp_path, datatype, metric):
    vectors = np.array([[2, 0], [0, 2], [1, 2]], dtype=bfloat16 if datatype == "bfloat16" else datatype)
    index = index_clustered_datapoints(
        [Datapoint("near"), Datapoint("far"), Datapoint("outside")], vectors,
        np.array([0, 0, 1]), redis_url=live_redis_url, overwrite_index=True,
        schema_path=str(write_schema(tmp_path, datatype, metric)),
    )
    try:
        stored = index.client.hget(index.key("near"), "embedding")
        assert buffer_to_array(stored, dtype=datatype) == [2, 0]
        core = nearest_to_centroid(index, [2, 0], 0, k=2)
        assert [row["doc_id"] for row in core] == ["near", "far"]
        full = furthest_from_centroid(index, 0, vectors[0])
        bounded = furthest_from_centroid(index, 0, vectors[0], top_n=1)
        assert [hit.doc_id for hit in full] == ["far", "near"]
        assert [hit.doc_id for hit in bounded] == ["far"]
        expected = 1 if metric == "cosine" else np.sqrt(8)
        assert full[0].distance == pytest.approx(expected, abs=0.02)
        assert bounded[0].distance == pytest.approx(full[0].distance, abs=0.02)
        outside = nearest_outside_cluster(index, 0, [2, 0], k=1)
        assert [hit.neighbor_doc_id for hit in outside] == ["outside"]
        expected = 1 - 1 / np.sqrt(5) if metric == "cosine" else np.sqrt(5)
        assert outside[0].distance == pytest.approx(expected, abs=0.02)
    finally:
        index.delete(drop=True)


@pytest.mark.integration
@pytest.mark.parametrize("datatype, value", [("int8", -128), ("uint8", 255)])
def test_integer_cosine_ranking_handles_unnegatable_centroid(live_redis_url, tmp_path, datatype, value):
    vectors = np.array([[value, 0], [0, 1]], dtype=datatype)
    index = index_clustered_datapoints(
        [Datapoint("near"), Datapoint("far")], vectors, np.array([0, 0]),
        redis_url=live_redis_url, overwrite_index=True,
        schema_path=str(write_schema(tmp_path, datatype)),
    )
    try:
        hits = furthest_from_centroid(index, 0, vectors[0], top_n=1)
        assert [hit.doc_id for hit in hits] == ["far"]
        assert hits[0].distance == pytest.approx(1, abs=0.02)
    finally:
        index.delete(drop=True)


@pytest.mark.integration
def test_float64_values_are_not_rounded_to_float32(live_redis_url, tmp_path):
    vectors = np.array([[1 + 1e-8, 0], [1 + 3e-8, 0]], dtype=np.float64)
    index = index_clustered_datapoints(
        [Datapoint("a"), Datapoint("b")], vectors, np.array([0, 0]),
        redis_url=live_redis_url, overwrite_index=True,
        schema_path=str(write_schema(tmp_path, "float64", "l2")),
    )
    try:
        stored = index.client.hget(index.key("a"), "embedding")
        assert buffer_to_array(stored, dtype="float64") == vectors[0].tolist()
        centroid = np.array([1 + 2e-8, 0], dtype=np.float64)
        hits = furthest_from_centroid(index, 0, centroid)
        assert [hit.distance for hit in hits] == pytest.approx([1e-8, 1e-8], abs=1e-15)
    finally:
        index.delete(drop=True)


@pytest.mark.integration
def test_float_cosine_query_can_negate_unsigned_input(live_redis_url, tmp_path):
    vectors = np.array([[1, 0], [0, 1]], dtype=np.uint8)
    index = index_clustered_datapoints(
        [Datapoint("near"), Datapoint("far")], vectors, np.array([0, 0]),
        redis_url=live_redis_url, overwrite_index=True,
        schema_path=str(write_schema(tmp_path, "float32")),
    )
    try:
        hits = furthest_from_centroid(index, 0, vectors[0], top_n=1)
        assert [hit.doc_id for hit in hits] == ["far"]
        assert hits[0].distance == pytest.approx(1)
    finally:
        index.delete(drop=True)
