# Architecture

## Pipeline

1. A source returns a list of `Datapoint` objects. Each has a `doc_id` and either text in `body` or a precomputed `vector`.
2. `embed_and_cluster_datapoints` uses supplied `Datapoint.vector` arrays or calls a RedisVL vectorizer on text bodies. The `embedding_model` convenience argument creates normalized FLOAT32 text embeddings.
3. K-means assigns each vector a cluster label and computes cluster centroids.
4. `index_clustered_datapoints` writes the document ID, body, cluster tag, and vector to a RedisVL search index.
5. A boundary method uses those arrays or the index to identify documents of interest.

`embed_and_cluster_datapoints` returns the vectors, labels, and centroids. Pass the datapoints, vectors, and labels to `index_clustered_datapoints` when a boundary method needs Redis; it returns the search index.

## Index schema

The bundled `topic_boundaries/schema.yml` defines an HNSW vector index with a `cluster_id` tag and cosine distance. Indexing adjusts the vector field's dimensions to match the vectors. Pass `schema_path` to `index_clustered_datapoints` to load a different schema, including one with Euclidean distance.

The `embedding` field's `datatype` controls both stored vector bytes and query
encoding. Custom schemas can use `FLOAT16`, `BFLOAT16`, `FLOAT32`, `FLOAT64`,
`INT8`, or `UINT8`. The bundled schema still defaults to `FLOAT32`. RedisVL
converts supplied vectors and centroids to the configured datatype, including
BFLOAT16 encoding. Integer conversion does not calibrate or rescale embeddings.
Prepare integer embeddings and query centroids using the same quantization.
Stored vectors must fit the target datatype. Out-of-range integer values and
floating-point conversions that produce infinity are rejected before replacing
an index.
The pipeline preserves supplied arrays' numeric values and datatype. K-means
uses floating-point arithmetic and returns its native centroid precision,
including FLOAT64 for FLOAT64 input. Parsed record vectors remain FLOAT32.
To retain FLOAT64 precision throughout, construct `Datapoint.vector` from
FLOAT64 arrays and use a FLOAT64 Redis schema for indexing and queries.

The Redis server and index algorithm must support the selected datatype.
FLOAT16 and BFLOAT16 require Redis Query Engine 2.10 or later. INT8 and UINT8
require Redis 8 or later. The local Compose service and CI use Redis 8. See
[Redis's vector field documentation](https://redis.io/docs/latest/develop/ai/search-and-query/vectors/)
for datatype and algorithm compatibility.

With `overwrite_index=False`, a matching existing index can receive more
records. Its vector dimensions, datatype, distance metric, key prefix, and
storage type must match the requested schema. A mismatch raises `ValueError`
before any records are written. A missing index is created. Records with IDs
already present in a compatible index can still replace those documents.

The distance metric affects the meaning of a score. For example, `max_distance_rankings` reads the configured metric: bounded floating-point cosine queries can search from the negated centroid, while integer datatypes and Euclidean queries rank all matching cluster vectors. Euclidean results are returned as distances.
Cross-boundary search also converts Redis's squared L2 score to Euclidean
distance; its cosine scores are cosine distances. `nearest_to_centroid` returns
raw Redis query rows and scores.

## What the methods share

All methods start from the same cluster labels and centroids. Max distance sort and cross-boundary search query Redis; convex hull and Voronoi methods work from the in-memory vector matrix. The methods return different forms of evidence, so their ranks are best compared within a method rather than treated as one universal score.
