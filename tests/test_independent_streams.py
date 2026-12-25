import numpy as np
import pytest

from scripts.eval_independent_streams import evaluate, independent_seed_streams


def test_seed_streams_are_reproducible_and_independent():
    first = independent_seed_streams(20, 1234)
    second = independent_seed_streams(20, 1234)
    assert first == second
    assert len(set(first["split"])) == 20
    assert len(set(first["initialization"])) == 20
    assert len(set(first["attack"])) == 20
    assert first["split"] != first["initialization"]
    assert first["split"] != first["attack"]
    assert first["initialization"] != first["attack"]


@pytest.mark.parametrize("replicates", [0, 1, -1])
def test_seed_streams_reject_too_few_replicates(replicates):
    with pytest.raises(ValueError):
        independent_seed_streams(replicates, 1234)


def test_small_followup_smoke_uses_separate_seeds_and_paired_attacks():
    result = evaluate(replicates=2, master_seed=9876,
                      epsilons=(0.10,), epochs=2, steps=2)
    assert result["replicates"] == 2
    assert len(result["trials"]) == 2
    for trial in result["trials"]:
        assert trial["split_seed"] != trial["initialization_seed"]
        assert trial["split_seed"] != trial["attack_seed"]
        assert trial["initialization_seed"] != trial["attack_seed"]
        assert len(trial["rows"]) == 1
        row = trial["rows"][0]
        assert np.isfinite(row["paired_difference_pp"])
    assert result["summary"][0]["replicates"] == 2
