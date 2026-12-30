import pytest

from scripts.train_adversarial import run_adversarial_training


def test_adversarial_training_smoke_reports_bounded_accuracies():
    result = run_adversarial_training(
        seed=7, epochs=1, epsilon=0.05, attack_steps=1
    )
    assert result["experiment"] == "full-batch-pgd-adversarial-training"
    assert result["train_examples"] > 0
    assert result["test_examples"] > 0
    assert 0.0 <= result["clean_test_accuracy"] <= 1.0
    assert 0.0 <= result["pgd_test_accuracy"] <= 1.0
    assert result["limitations"]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"epochs": 0}, "epochs"),
        ({"epsilon": 1.1}, "epsilon"),
        ({"attack_steps": 0}, "attack_steps"),
    ],
)
def test_adversarial_training_rejects_invalid_configuration(kwargs, message):
    with pytest.raises(ValueError, match=message):
        run_adversarial_training(**kwargs)
