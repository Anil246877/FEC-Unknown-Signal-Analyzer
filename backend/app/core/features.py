
import numpy as np


def entropy(bits):
    bits = np.asarray(bits, dtype=np.int8)
    if bits.size == 0:
        return 0.0
    p = np.mean(bits)
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-(p * np.log2(p) + (1 - p) * np.log2(1 - p)))


def transition_rate(bits):
    bits = np.asarray(bits, dtype=np.int8)
    if len(bits) < 2:
        return 0.0
    return float(np.mean(bits[1:] != bits[:-1]))


def autocorrelation_peak(bits, max_lag=30):
    bits = 2 * np.asarray(bits, dtype=np.int8) - 1
    if len(bits) < 3:
        return 0.0
    x = bits - np.mean(bits)
    denom = np.dot(x, x)
    if denom == 0:
        return 0.0
    vals = []
    for lag in range(1, min(max_lag, len(bits) - 1) + 1):
        vals.append(abs(np.dot(x[:-lag], x[lag:]) / denom))
    return float(max(vals)) if vals else 0.0


def divisibility_score(n, block):
    if n == 0:
        return 0.0
    return 1.0 if n % block == 0 else 0.0


def repetition_agreement(bits, repeat=3):
    bits = np.asarray(bits, dtype=np.int8)
    usable = len(bits) - (len(bits) % repeat)
    if usable < repeat:
        return 0.0
    groups = bits[:usable].reshape(-1, repeat)
    return float(np.mean(np.all(groups == groups[:, :1], axis=1)))


def hamming74_syndrome_validity(bits):
    """
    For codewords [p1,p2,d1,p3,d2,d3,d4].
    Returns fraction of complete blocks with zero syndrome.
    """
    bits = np.asarray(bits, dtype=np.int8)
    usable = len(bits) - (len(bits) % 7)
    if usable < 7:
        return 0.0

    blocks = bits[:usable].reshape(-1, 7)
    p1, p2, d1, p3, d2, d3, d4 = blocks.T
    s1 = p1 ^ d1 ^ d2 ^ d4
    s2 = p2 ^ d1 ^ d3 ^ d4
    s3 = p3 ^ d2 ^ d3 ^ d4
    return float(np.mean((s1 | s2 | s3) == 0))


def pair_structure_score(bits):
    bits = np.asarray(bits, dtype=np.int8)
    usable = len(bits) - (len(bits) % 2)
    if usable < 2:
        return 0.0
    pairs = bits[:usable].reshape(-1, 2)
    # A convolutional rate-1/2 stream tends to have a non-uniform
    # distribution of output pairs. Compare pair entropy to maximum.
    codes = pairs[:, 0] * 2 + pairs[:, 1]
    counts = np.bincount(codes, minlength=4) / len(codes)
    nz = counts[counts > 0]
    h = -np.sum(nz * np.log2(nz))
    return float(1.0 - h / 2.0)


def block_periodicity(bits, block):
    bits = np.asarray(bits, dtype=np.int8)
    usable = len(bits) - (len(bits) % block)
    if usable < 2 * block:
        return 0.0
    blocks = bits[:usable].reshape(-1, block)
    # Similarity of adjacent codeword blocks; useful as a weak structural feature.
    return float(np.mean(np.all(blocks[1:] == blocks[:-1], axis=1)))


FEATURE_NAMES = [
    "length_norm",
    "zero_ratio",
    "one_ratio",
    "entropy",
    "transition_rate",
    "autocorrelation",
    "div3",
    "div7",
    "div15",
    "repeat3_agreement",
    "hamming74_validity",
    "pair_structure",
    "period3",
    "period7",
    "period15",
]


def extract_features(bits):
    bits = np.asarray(bits, dtype=np.int8)

    n = len(bits)

    length_norm = n / 5000.0

    if length_norm > 2.0:
        length_norm = 2.0

    values = [
        length_norm,

        float(np.mean(bits == 0)) if n else 0.0,

        float(np.mean(bits == 1)) if n else 0.0,

        entropy(bits),

        transition_rate(bits),

        autocorrelation_peak(bits),

        divisibility_score(n, 3),

        divisibility_score(n, 7),

        divisibility_score(n, 15),

        repetition_agreement(bits, 3),

        hamming74_syndrome_validity(bits),

        pair_structure_score(bits),

        block_periodicity(bits, 3),

        block_periodicity(bits, 7),

        block_periodicity(bits, 15),
    ]

    return {
        name: float(value)
        for name, value in zip(FEATURE_NAMES, values)
    }