# Topic Boundaries
Find documents near the edges of clusters in a text corpus or another vector space.

Topic Boundaries loads data, creates embeddings or accepts vectors you already have, clusters them with K-means, and offers several ways to rank boundary documents.

## Why explore topic boundaries?

The project starts from an idea: a topic's most representative documents may
describe familiar ground, while documents farther from its center may suggest
questions, connections, or directions worth exploring. Finding those documents
gives a reader a practical place to begin investigating the edges of a field.

This is the motivation for studying boundaries, and a hypothesis to investigate.
The library locates edges in an embedding space built from the corpus you
provide. Whether a selected document points to an open research question or a
useful connection still requires reading it in context.

## When to use it

- **Explore a research corpus.** Group papers into topics, inspect representative
  papers near each centroid, and assemble a short list of peripheral papers for
  further reading. This can help frame questions to investigate beyond a
  topic's common themes.
- **Look for connections between topics.** Find documents in other clusters
  near a topic's centroid, then examine what the topics share and where their
  content differs.
- **Compare different kinds of edges.** Inspect documents far from a centroid,
  on a convex hull, or near a K-means decision boundary. Each method asks a
  different question, so comparing their selections can guide a closer look
  at the corpus.

You can use the same workflow with embeddings you already have, including
non-text features. The boundary calculations operate on vectors, while the
document IDs let you return to the source material for interpretation.

## What a boundary result means

A selected document is a candidate for inspection. Distance from a cluster
center can reflect an unusual combination of ideas, a narrow subtopic, an
outlier, or a problem with the data. The corpus, embedding model, distance
metric, and clustering choices all affect the result.

Geometric position alone does not establish novelty, usefulness, or the
frontier of human knowledge. Use the selections alongside representative
documents and your own domain knowledge. The
[Boundary Methods guide](concepts/boundary_methods.md) explains what each score
measures and how to interpret it.

## Quick Start

From the repository root, install the package and start the local Redis Stack:

```bash
pip install -e ".[dev]"
docker compose up -d
```

Run a first boundary query with the included sample corpus:

```python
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
)
index = index_clustered_datapoints(
    datapoints,
    vectors,
    labels,
    redis_url=settings.redis_url,
    overwrite_index=True,
)
hits = max_distance_rankings(
    index,
    centroids,
    n_clusters=5,
    top_n_per_cluster=3,
)
for hit in hits:
    print(hit.cluster_id, hit.doc_id, hit.distance)
```

The first run may download the embedding model. See [Getting Started](user_guide/getting_started.md) for a walkthrough, or [Data Sources](user_guide/data_sources.md) to supply your own vectors.

## Explore the Docs

::::{grid} 2
:gutter: 3

:::{grid-item-card} 📖 Concepts
:link: concepts/index
:link-type: doc

Understand the pipeline and compare boundary methods.
:::

:::{grid-item-card} 🚀 User Guides
:link: user_guide/index
:link-type: doc

Install the project, load data, and run an analysis.
:::

:::{grid-item-card} 📚 API Reference
:link: api/index
:link-type: doc

Find the main classes, functions, and return values.
:::

:::{grid-item-card} 🧪 Examples
:link: examples/index
:link-type: doc

Run text, precomputed-vector, method-comparison, and visualization examples.
:::

::::

```{toctree}
:maxdepth: 2
:hidden:

Concepts <concepts/index>
User Guides <user_guide/index>
API <api/index>
Examples <examples/index>
```
