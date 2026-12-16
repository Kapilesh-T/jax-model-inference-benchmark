import pytest

from serve import predict


def test_prediction():
    assert predict([1] * 8) == [8.0, 8.0]


@pytest.mark.parametrize("values", [[], [True] * 8, [float("nan")] * 8,
                                    [10001] * 8, ["1"] * 8])
def test_reject(values):
    with pytest.raises(ValueError):
        predict(values)
