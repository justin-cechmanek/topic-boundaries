"""Keep the complete Python examples executable with the current public API."""

import re
from functools import partial
from pathlib import Path

import pytest

from topic_boundaries import Settings


@pytest.mark.integration
@pytest.mark.parametrize(
    "name",
    ["text_corpus", "precomputed_euclidean", "compare_methods", "visualize"],
)
def test_documented_example_runs(name, redis_url, schema_path, monkeypatch):
    redis = pytest.importorskip("redis")
    try:
        redis.from_url(redis_url).ping()
    except redis.RedisError:
        pytest.skip("Redis Stack not reachable")

    monkeypatch.setenv("REDIS_URL", redis_url)
    monkeypatch.setattr(
        Settings, "from_config", partial(Settings.from_config, schema_path=Path(schema_path))
    )
    page = Path(__file__).resolve().parents[1] / "docs" / "examples" / f"{name}.md"
    block = re.search(r"```python\n(.*?)\n```", page.read_text(encoding="utf-8"), re.S)
    assert block is not None, f"missing runnable Python block in {page}"
    scope = {"__name__": "__main__"}
    try:
        exec(compile(block.group(1), str(page), "exec"), scope)
    finally:
        index = scope.get("index")
        if index is not None and index.exists():
            index.delete(drop=True)
