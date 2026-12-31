import math

import pytest

from scripts.eval_robustness import _validate_experiment


@pytest.mark.parametrize(
    "seeds,epsilons,epochs,steps,message",
    [
        ((), (0.0, 0.1), 2, 2, "seeds"),
        ((1, 1), (0.0, 0.1), 2, 2, "unique"),
        ("42", (0.0, 0.1), 2, 2, "seeds"),
        ((1,), (), 2, 2, "epsilons"),
        ((1,), (0.1, 0.2), 2, 2, "start at zero"),
        ((1,), (0.0, 0.1, 0.1), 2, 2, "increase strictly"),
        ((1,), (0.0, float("nan")), 2, 2, "increase strictly"),
        ((1,), (0.0, math.inf), 2, 2, "increase strictly"),
        ((1,), (0.0, 1.01), 2, 2, "increase strictly"),
        ((1,), (0.0, True), 2, 2, "increase strictly"),
        ((1,), (0.0, 0.1), 0, 2, "epochs"),
        ((1,), (0.0, 0.1), True, 2, "epochs"),
        ((1,), (0.0, 0.1), 2, 0, "steps"),
        ((1,), (0.0, 0.1), 2, 1.5, "steps"),
        ((1,), (0.0, 0.1), 2, True, "steps"),
        ((1,), (0.0, 0.1), 2, 101, "steps"),
    ],
)
def test_invalid_experiment_plan_rejected(seeds, epsilons, epochs, steps, message):
    with pytest.raises(ValueError, match=message):
        _validate_experiment(seeds, epsilons, epochs, steps)


def test_valid_experiment_plan_normalizes_numeric_inputs():
    assert _validate_experiment([42, 43], [0, 0.1, 0.2], 3, 5) == (
        (42, 43), (0.0, 0.1, 0.2), 3, 5
    )
