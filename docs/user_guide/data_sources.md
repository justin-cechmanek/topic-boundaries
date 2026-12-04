# Data Sources

A source returns `list[Datapoint]`. Pass that list to `embed_and_cluster_datapoints`, then pass it with the returned vectors and labels to `index_clustered_datapoints`. You can use a built-in loader or create `Datapoint` objects yourself.

| Loader | Input |
| --- | --- |
| `JsonlSource(path)` | One JSON object per line |
| `JsonSource(path, id_col=..., ...)` | A JSON array of objects |
| `CsvSource(path, id_col=..., ...)` | CSV rows |
| `RecordsSource(records, id_col=..., ...)` | An in-memory iterable of dictionaries |
| `TextFileSource(path)` / `TextDirSource(path)` | Text and Markdown, split into chunks |
| `PdfSource(path)` | One PDF, a directory, or a list of PDFs; requires the `corpus` extra |
| `ArxivSource(query)` | arXiv search results |
| `ArxivPaperSource(id_or_url, fetch_pdf=True)` | One paper's abstract or PDF chunks |

## Structured records

For CSV, JSON arrays, and in-memory records, use `id_col` for document identity and either `body_col` for text or `vector_col` for existing vectors. `meta_cols` copies selected fields into each datapoint's metadata.

```python
from topic_boundaries import CsvSource

datapoints = CsvSource(
    "papers.csv",
    id_col="paper_id",
    body_col="abstract",
    meta_cols=["title", "year"],
).load()
```

`JsonlSource` also recognizes records containing `abstract` and `arxiv_link`, as well as generic `doc_id` and `body` records. A record with a `vector` or `embedding` field can omit text.

## Precomputed vectors

When every datapoint already has a `vector`, call `embed_and_cluster_datapoints`
without an embedding option. The pipeline uses those arrays directly and
preserves their numeric values and datatype. Every vector must have the same
width and contain finite numbers. Partially supplied vectors are rejected.
The vectors may come from another embedding model or a non-text domain.

See the [Euclidean precomputed-vector example](../examples/precomputed_euclidean.md)
for a complete clustering, schema, and indexing workflow.

## RedisVL vectorizers

Pass a RedisVL vectorizer directly when you want to choose and configure the
embedding provider yourself:

```python
from redisvl.utils.vectorize import HFTextVectorizer
from topic_boundaries import JsonlSource, embed_and_cluster_datapoints

datapoints = JsonlSource("datasets/sample.jsonl").load()
vectorizer = HFTextVectorizer(model="sentence-transformers/all-MiniLM-L6-v2")
vectors, labels, centroids = embed_and_cluster_datapoints(
    datapoints, n_clusters=5, vectorizer=vectorizer,
)
```

The pipeline calls `vectorizer.embed_many()` on the text bodies, passing
`embed_batch_size` as `batch_size`. The vectorizer controls its own normalization.
To use the default normalized text path, pass `embedding_model` instead.
Supplied datapoint vectors, `vectorizer`, and `embedding_model` are mutually
exclusive so existing embeddings are never silently overwritten or mixed with
a different vector space. See
[RedisVL's vectorizer guide](https://redis.io/docs/latest/develop/ai/redisvl/user_guide/how_to_guides/vectorizers/)
for supported providers and custom vectorizers.

## Upgrading to 0.3.0

Version 0.3.0 requires RedisVL 0.13 or later and removes `PrecomputedEmbedder`,
`HFTextEmbedder`, the `Embedder` protocol, and the `embedder` keyword:

- Replace `embedder=PrecomputedEmbedder()` with no embedding option. Put each
  supplied vector on its `Datapoint.vector` as before.
- Replace `embedder=HFTextEmbedder(model=...)` with `embedding_model=...` to
  keep normalized FLOAT32 text embeddings. Set batching with `embed_batch_size`.
- Replace custom `Embedder` implementations with a RedisVL `BaseVectorizer`
  or `CustomVectorizer` and pass it as `vectorizer=...`.

The pipeline no longer rounds supplied FLOAT64 arrays and their K-means
centroids to FLOAT32. Record loaders still parse vectors as FLOAT32, so construct
`Datapoint` objects with FLOAT64 arrays when that precision matters.

## Text and PDF chunks

Text, Markdown, and PDF loaders create one chunk per paragraph, using blank lines
as paragraph separators. A single line break stays within its paragraph. A
paragraph longer than `max_chars` is split into smaller chunks, with `overlap`
characters of context between them. Overlap never crosses into another paragraph.
Empty paragraphs are ignored.

Each chunk has its source path and chunk index in `meta`. Markdown headings and
fence markers are removed before chunking. Code inside the fences is retained.

Paragraph-based chunking changes chunk counts and numbered document IDs compared
with the previous paragraph-packing behavior. Rebuild an existing corpus from
its source files when switching to this behavior.
