import sys
from types import SimpleNamespace

from vllm.ray.lazy_utils import is_in_ray_actor, is_ray_initialized


def test_ray_status_checks_do_not_import_ray(monkeypatch):
    monkeypatch.delitem(sys.modules, "ray", raising=False)

    assert not is_ray_initialized()
    assert not is_in_ray_actor()
    assert "ray" not in sys.modules


def test_ray_status_checks_use_an_already_imported_ray(monkeypatch):
    ray = SimpleNamespace(
        is_initialized=lambda: True,
        get_runtime_context=lambda: SimpleNamespace(
            get_actor_id=lambda: "actor-id"),
    )
    monkeypatch.setitem(sys.modules, "ray", ray)

    assert is_ray_initialized()
    assert is_in_ray_actor()