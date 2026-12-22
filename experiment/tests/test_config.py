"""Config merge/resolve/hash tests."""
from src.config_util import deep_merge, resolve_config, config_hash, set_seed, run_id


def test_deep_merge():
    base = {"a": {"x": 1, "y": 2}, "b": 3}
    over = {"a": {"y": 20, "z": 30}, "c": 4}
    m = deep_merge(base, over)
    assert m == {"a": {"x": 1, "y": 20, "z": 30}, "b": 3, "c": 4}
    assert base["a"]["y"] == 2      # base not mutated


def test_resolve_sets_seed_everywhere():
    shared = {"data": {"seed": 17}, "trainer": {}}
    method = {"method": {"lambda_pair": 0.5}}
    r = resolve_config(shared, method, 29)
    assert r["data"]["seed"] == 29 and r["trainer"]["seed"] == 29 and r["_meta"]["seed"] == 29
    assert r["method"]["lambda_pair"] == 0.5


def test_config_hash_ignores_meta_and_is_stable():
    r = {"data": {"seed": 17}, "_meta": {"seed": 17, "time": "now"}}
    r2 = {"data": {"seed": 17}, "_meta": {"seed": 17, "time": "later"}}
    assert config_hash(r) == config_hash(r2)       # _meta excluded
    r3 = {"data": {"seed": 29}, "_meta": {}}
    assert config_hash(r) != config_hash(r3)


def test_run_id_format():
    rid = run_id("rlcr", "A", 17, "abcdef1234567890", "0123456789ab")
    assert rid.startswith("medicalvqa__method-rlcr__track-A__seed-17__cfg-abcdef123456__code-")
