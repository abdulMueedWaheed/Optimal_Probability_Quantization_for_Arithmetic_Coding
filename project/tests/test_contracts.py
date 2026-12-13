from checks import check_quantization_output


def test_invalid_quantization_outputs():

    p = [0.7, 0.2, 0.1]
    M = 8

    bad_outputs = [
        ([6, 2, 1], ValueError),  # Wrong sum
        ([5, 3, 0], ValueError),  # Zero allocation
        ([5.0, 2, 1], TypeError), # Float allocation
    ]

    for output, error in bad_outputs:
        try:
            check_quantization_output(p, output, M)
        except error:
            pass
        else:
            raise AssertionError(
                f"Expected {error.__name__} for {output}"
            )