"""Check deterministic inputs from the original training implementation."""

from src.data import schedule
from src.protocol import seed_derivation as rng


def test_protocol_v2_seeds():
    assert schedule.PROTOCOL_VERSION == rng.PROTOCOL_VERSION == "protocol_v2"
    # CPU RNG seed, example prompt seed, and first epoch shuffle seed.
    expected = {
        17: (8439108045625100316, 3472435295, 7219165345276954492),
        29: (709324555706076513, 3686663989, 16810696593120087334),
        43: (5256270233771362582, 3216117054, 14561145103895390572),
    }
    for seed, (cpu, prompt, epoch) in expected.items():
        assert rng.global_rng_seeds(seed)["torch_cpu"] == cpu
        assert rng.prompt_request_seed(seed, 1, "row0") == prompt
        assert schedule.derive_epoch_seed(schedule.PROTOCOL_VERSION, seed, 1) == epoch
