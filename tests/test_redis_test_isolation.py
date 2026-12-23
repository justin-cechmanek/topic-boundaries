import pytest
from conftest import make_index, write_schema


def test_application_connection_settings_are_ignored(monkeypatch, request):
    monkeypatch.delenv("TEST_REDIS_URL", raising=False)
    monkeypatch.setenv("REDIS_URL", "redis://production.example.invalid:6379/0")
    monkeypatch.setenv("REDIS_HOST", "production.example.invalid")
    assert request.getfixturevalue("redis_url") == "redis://localhost:6379/0"


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "[::1]"])
def test_explicit_local_test_port_is_used(monkeypatch, request, host):
    url = f"redis://{host}:16379/0"
    monkeypatch.setenv("TEST_REDIS_URL", url)
    assert request.getfixturevalue("redis_url") == url


@pytest.mark.parametrize("host", ["production.example.invalid", "localhost.example.invalid", "192.0.2.1"])
def test_remote_test_hosts_are_rejected(monkeypatch, request, host):
    monkeypatch.setenv("TEST_REDIS_URL", f"redis://{host}:6379/0")
    with pytest.raises(pytest.UsageError, match="disposable local Redis"):
        request.getfixturevalue("redis_url")


@pytest.mark.integration
def test_loading_and_deleting_one_test_index_preserves_another(redis_url, tmp_path):
    original = make_index(
        redis_url, ["same-id"], ["original"], [[1.0, 0.0]], [0],
        dim=2, schema_path=str(write_schema(tmp_path)),
    )
    other = None
    try:
        other = make_index(
            redis_url, ["same-id"], ["other"], [[0.0, 1.0]], [0],
            dim=2, schema_path=str(write_schema(tmp_path)),
        )
        other.delete(drop=True)
        assert original.exists()
        assert original.client.hget(original.key("same-id"), "body") == b"original"
    finally:
        if other is not None and other.exists():
            other.delete(drop=True)
        if original.exists():
            original.delete(drop=True)
