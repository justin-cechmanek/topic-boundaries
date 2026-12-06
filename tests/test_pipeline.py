import numpy as np
import pytest
from ml_dtypes import bfloat16
from redisvl.utils.vectorize import CustomVectorizer

from topic_boundaries import Datapoint, embed_and_cluster_datapoints


def text_features(text):
    return [float(len(text)), float(text.count("a"))]


@pytest.mark.parametrize("dtype", [np.float16, bfloat16, np.float32, np.float64, np.int8, np.uint8])
def test_precomputed_vectors_need_no_embedder(dtype):
    expected = np.array([[1, 0], [0, 2]], dtype=dtype)
    points = [Datapoint(str(i), vector=row) for i, row in enumerate(expected)]
    vectors, labels, centroids = embed_and_cluster_datapoints(points, n_clusters=1)
    np.testing.assert_array_equal(vectors, expected)
    assert vectors.dtype == expected.dtype
    np.testing.assert_array_equal(labels, [0, 0])
    np.testing.assert_allclose(centroids, [[0.5, 1]])


def test_precomputed_float64_precision_is_preserved():
    expected = np.array([[1 + 1e-8, 0], [1 + 3e-8, 0]], dtype=np.float64)
    points = [Datapoint(str(i), vector=row) for i, row in enumerate(expected)]
    vectors, _, centroids = embed_and_cluster_datapoints(points, n_clusters=1)
    np.testing.assert_array_equal(vectors, expected)
    assert centroids.dtype == np.float64
    np.testing.assert_allclose(centroids, [[1 + 2e-8, 0]], rtol=0, atol=1e-15)


def test_precomputed_rejects_missing_vector():
    with pytest.raises(ValueError, match="every point"):
        embed_and_cluster_datapoints(
            [Datapoint("a", vector=np.array([1, 0])), Datapoint("b", body="text")],
            n_clusters=1,
        )


def test_precomputed_rejects_ragged_dims():
    with pytest.raises(ValueError, match="inconsistent shapes"):
        embed_and_cluster_datapoints(
            [Datapoint("a", vector=np.array([1, 0])), Datapoint("b", vector=np.array([1, 0, 0]))],
            n_clusters=1,
        )


def test_precomputed_rejects_empty():
    with pytest.raises(ValueError, match="at least one"):
        embed_and_cluster_datapoints([], n_clusters=1)


@pytest.mark.parametrize("vector", [
    np.array([]), np.array(1), np.array([np.nan, 0]), np.array([np.inf, 0]),
    np.array([1j, 0]), np.array(["a", "b"]),
])
def test_invalid_vectors_are_rejected(vector):
    with pytest.raises(ValueError, match="matrix|finite numeric"):
        embed_and_cluster_datapoints([Datapoint("a", vector=vector)], n_clusters=1)


def test_redisvl_vectorizer_embeds_text_in_order():
    points = [Datapoint("a", body="alpha"), Datapoint("b", body="bbb")]
    vectors, labels, centroids = embed_and_cluster_datapoints(
        points, n_clusters=1, vectorizer=CustomVectorizer(embed=text_features), embed_batch_size=1,
    )
    np.testing.assert_array_equal(vectors, [[5, 2], [3, 0]])
    np.testing.assert_array_equal(labels, [0, 0])
    np.testing.assert_allclose(centroids, [[4, 1]])


def test_incomplete_vectorizer_results_are_rejected():
    vectorizer = CustomVectorizer(
        embed=text_features, embed_many=lambda contents: [text_features(contents[0])],
    )
    with pytest.raises(ValueError):
        embed_and_cluster_datapoints(
            [Datapoint("a", body="alpha"), Datapoint("b", body="bbb")],
            n_clusters=1, vectorizer=vectorizer,
        )


def test_text_requires_a_vectorizer_or_model():
    with pytest.raises(ValueError, match="Provide datapoint vectors"):
        embed_and_cluster_datapoints([Datapoint("a", body="text")], n_clusters=1)


def test_model_and_vectorizer_are_mutually_exclusive():
    with pytest.raises(ValueError, match="not both"):
        embed_and_cluster_datapoints(
            [Datapoint("a", body="text")], n_clusters=1,
            vectorizer=CustomVectorizer(embed=text_features), embedding_model="unused",
        )


@pytest.mark.parametrize("source", ["vectorizer", "embedding_model"])
def test_existing_vectors_and_embedding_options_are_mutually_exclusive(source):
    kwargs = {source: CustomVectorizer(embed=text_features) if source == "vectorizer" else "unused"}
    with pytest.raises(ValueError, match="only one"):
        embed_and_cluster_datapoints(
            [Datapoint("a", vector=np.array([1, 0]))], n_clusters=1, **kwargs,
        )
