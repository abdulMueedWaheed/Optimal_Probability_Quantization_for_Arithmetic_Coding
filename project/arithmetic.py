"""Static arithmetic coding with an inclusive 48-bit interval and MSB-first bytes.

The caller supplies the same positive frequency table and symbol count on decode.
The stream is intended for round-trip experiments on intact data.
"""
from bisect import bisect_right
from itertools import accumulate
from operator import index

BITS = 48
FULL = 1 << BITS
HALF = FULL // 2
QUARTER = FULL // 4


def cumulative(frequencies):
    counts = list(map(index, frequencies))
    if not counts or min(counts) < 1 or sum(counts) > QUARTER:
        raise ValueError("need positive counts with total at most 2^46")
    return list(accumulate(counts, initial=0))


def narrow(low, high, cdf, symbol):
    width = high - low + 1
    return (low + width * cdf[symbol] // cdf[-1],
            low + width * cdf[symbol + 1] // cdf[-1] - 1)


def offset(low, high):
    # A shared leading bit can be emitted. A middle-half interval
    # defers a complementary bit until the next shared bit is known.
    if high < HALF:
        return 0
    if low >= HALF:
        return HALF
    if low >= QUARTER and high < 3 * QUARTER:
        return QUARTER
    return None


def encode(symbols, frequencies):
    """Return packed bytes and the number of meaningful bits before padding."""
    cdf = cumulative(frequencies)
    low, high = 0, FULL - 1
    data = bytearray()
    pending = used = 0

    def write(bit):
        nonlocal used
        if used % 8 == 0:
            data.append(0)
        data[-1] |= bit << (7 - used % 8)
        used += 1

    def emit(bit):
        nonlocal pending
        write(bit)
        for _ in range(pending):
            write(1 - bit)
        pending = 0

    for symbol in symbols:
        s = index(symbol)
        if not 0 <= s < len(cdf) - 1:
            raise ValueError("symbol outside the frequency table")
        low, high = narrow(low, high, cdf, s)
        while (shift := offset(low, high)) is not None:
            if shift == QUARTER:
                pending += 1
            else:
                emit(int(shift == HALF))
            low, high = 2 * (low - shift), 2 * (high - shift) + 1

    pending += 1
    emit(int(low >= QUARTER))
    return bytes(data), used


def decode(data, frequencies, count):
    """Yield exactly count symbols. Termination allows implicit trailing zero bits."""
    if count < 0 or not data:
        raise ValueError("need a nonnegative count and a nonempty payload")
    cdf = cumulative(frequencies)
    low, high = 0, FULL - 1
    pos = 0

    def read():
        nonlocal pos
        if pos >= len(data) * 8:
            return 0
        bit = (data[pos // 8] >> (7 - pos % 8)) & 1
        pos += 1
        return bit

    code = 0
    for _ in range(BITS):
        code = 2 * code + read()
    for _ in range(count):
        target = ((code - low + 1) * cdf[-1] - 1) // (high - low + 1)
        s = bisect_right(cdf, target) - 1
        yield s
        low, high = narrow(low, high, cdf, s)
        while (shift := offset(low, high)) is not None:
            low, high = 2 * (low - shift), 2 * (high - shift) + 1
            code = 2 * (code - shift) + read()
