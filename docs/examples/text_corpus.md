# Rank a text corpus

Install `pip install -e ".[dev]"` and start the local Redis Stack. The first
run may download the configured sentence-transformers model. This example
uses the illustrative 20-record corpus and prints three farthest documents in
each cluster.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import yaml

from topic_boundaries import (
    JsonlSource,
    Settings,
    embed_and_cluster_datapoints,
    index_clustered_datapoints,
    max_distance_rankings,
)

settings = Settings.from_config()
datapoints = JsonlSource("datasets/sample.jsonl").load()
vectors, labels, centroids = embed_and_cluster_datapoints(
    datapoints,
    n_clusters=5,
    embedding_model=settings.embedding_model,
    kmeans_random_state=settings.kmeans_random_state,
    kmeans_n_init=settings.kmeans_n_init,
)
schema = yaml.safe_load(settings.schema_path.read_text(encoding="utf-8"))
name = f"topic_boundaries_example_{uuid4().hex}"
schema["index"].update(name=name, prefix=f"{name}:")
with TemporaryDirectory() as directory:
    schema_path = Path(directory) / "schema.yml"
    schema_path.write_text(yaml.safe_dump(schema), encoding="utf-8")
    index = index_clustered_datapoints(
        datapoints,
        vectors,
        labels,
        redis_url=settings.redis_url,
        schema_path=str(schema_path),
        overwrite_index=True,
    )
    try:
        hits = max_distance_rankings(index, centroids, n_clusters=5, top_n_per_cluster=3)
        for hit in hits:
            print(hit.cluster_id, hit.rank_in_cluster, hit.doc_id, hit.distance)
    finally:
        index.delete(drop=True)
```

`labels[i]` is the cluster assigned to `datapoints[i]`. A `BoundaryHit` gives
the document ID, text, distance, and rank within its cluster. The default
schema uses cosine distance. The example gives its temporary index a unique
name and key prefix, then deletes only that index and its documents.
