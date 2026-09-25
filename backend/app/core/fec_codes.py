
import numpy as np


def hamming74_encode(bits):
    bits = np.asarray(bits, dtype=np.int8)
    usable = len(bits) - (len(bits) % 4)
    out = []
    for d1, d2, d3, d4 in bits[:usable].reshape(-1, 4):
        p1 = d1 ^ d2 ^ d4
        p2 = d1 ^ d3 ^ d4
        p3 = d2 ^ d3 ^ d4
        out.extend([p1, p2, d1, p3, d2, d3, d4])
    return np.asarray(out, dtype=np.int8)


def hamming74_decode(bits):
    bits = np.asarray(bits, dtype=np.int8)
    usable = len(bits) - (len(bits) % 7)
    corrected = 0
    data = []
    for block in bits[:usable].reshape(-1, 7).copy():
        p1, p2, d1, p3, d2, d3, d4 = block
        s1 = p1 ^ d1 ^ d2 ^ d4
        s2 = p2 ^ d1 ^ d3 ^ d4
        s3 = p3 ^ d2 ^ d3 ^ d4
        pos = int(s1 + 2*s2 + 4*s3)
        if 1 <= pos <= 7:
            block[pos - 1] ^= 1
            corrected += 1
        data.extend([block[2], block[4], block[5], block[6]])
    return np.asarray(data, dtype=np.int8), corrected


def repetition_encode(bits, repeat=3):
    return np.repeat(np.asarray(bits, dtype=np.int8), repeat)


def repetition_decode(bits, repeat=3):
    bits = np.asarray(bits, dtype=np.int8)
    usable = len(bits) - (len(bits) % repeat)
    groups = bits[:usable].reshape(-1, repeat)
    decoded = (np.mean(groups, axis=1) >= 0.5).astype(np.int8)
    return decoded


def convolutional_encode(bits):
    bits = np.asarray(bits, dtype=np.int8)
    state = 0
    out = []
    for bit in bits:
        state = ((state << 1) | int(bit)) & 0b111
        g1 = ((state >> 2) & 1) ^ ((state >> 1) & 1) ^ (state & 1)
        g2 = ((state >> 2) & 1) ^ (state & 1)
        out.extend([g1, g2])
    return np.asarray(out, dtype=np.int8)


def convolutional_viterbi_decode(received):
    """
    Hard-decision Viterbi decoder for the same rate-1/2, K=3 encoder above.
    """
    received = np.asarray(received, dtype=np.int8)
    usable = len(received) - (len(received) % 2)
    received = received[:usable]
    if len(received) == 0:
        return np.array([], dtype=np.int8)

    INF = 10**9
    # State is two memory bits. Encoder state uses 3 bits including current input.
    metrics = np.full(4, INF, dtype=np.int64)
    metrics[0] = 0
    paths = [[[] for _ in range(4)] for _ in range(len(received)//2 + 1)]

    for t, pair in enumerate(received.reshape(-1, 2), start=1):
        new_metrics = np.full(4, INF, dtype=np.int64)
        new_paths = [None] * 4
        for prev in range(4):
            if metrics[prev] >= INF:
                continue
            for bit in (0, 1):
                state = ((prev << 1) | bit) & 0b111
                g1 = ((state >> 2) & 1) ^ ((state >> 1) & 1) ^ (state & 1)
                g2 = ((state >> 2) & 1) ^ (state & 1)
                next_state = state & 0b11
                cost = int(g1 != pair[0]) + int(g2 != pair[1])
                candidate = metrics[prev] + cost
                if candidate < new_metrics[next_state]:
                    new_metrics[next_state] = candidate
                    new_paths[next_state] = paths[t-1][prev] + [bit]
        metrics = new_metrics
        paths[t] = [p if p is not None else [] for p in new_paths]

    best_state = int(np.argmin(metrics))
    return np.asarray(paths[-1][best_state], dtype=np.int8)
