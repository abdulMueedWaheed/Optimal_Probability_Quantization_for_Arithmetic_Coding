import hashlib, sys

def h(line): return hashlib.blake2b(line.strip().encode("utf-8"), digest_size=8).digest()

def long_lines(path, min_chars=30):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if len(line.strip()) >= min_chars:
                yield h(line)

small, big = sys.argv[1], sys.argv[2]            # lines of `small` are looked up in `big`
ref = set(long_lines(small))
hit = {k for k in long_lines(big) if k in ref}
print(f"{len(hit):,} of {len(ref):,} distinct long lines of {small} also appear in {big} ({100 * len(hit) / len(ref):.1f}%)")