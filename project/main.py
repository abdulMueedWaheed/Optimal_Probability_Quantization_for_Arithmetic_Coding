import math

from checks import check_probability_distribution, check_quantization_output
from utils import quantization_overhead, kl_divergence, approx
from quantizers import naive_quantizer
from tests import all_tests

if __name__ == "__main__":
    all_tests()
    