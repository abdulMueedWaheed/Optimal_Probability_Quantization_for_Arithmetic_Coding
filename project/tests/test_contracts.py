import pytest

from checks import check_quantization_output


@pytest.mark.parametrize(
    ("output", "error"),
    [
        ([6, 2, 1], ValueError),
        ([5, 3, 0], ValueError),
        ([5.0, 2, 1], TypeError),
    ],
)
def test_invalid_quantization_outputs(output, error):
    p = [0.7, 0.2, 0.1]
    M = 8

    with pytest.raises(error):
        check_quantization_output(p, output, M)