
from pathlib import Path
import numpy as np
import pandas as pd
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.fec_codes import (
    hamming74_encode,
    repetition_encode,
    convolutional_encode,
)
from app.core.features import extract_features, FEATURE_NAMES


RNG = np.random.default_rng(42)


def add_bit_errors(bits, snr_db):
    """
    BPSK-equivalent hard-decision channel.
    Higher SNR -> lower bit error probability.
    """
    bits = np.asarray(bits, dtype=np.int8).copy()
    ber = 0.5 * np.exp(-max(snr_db, -5) / 3.5)
    ber = float(np.clip(ber, 0.001, 0.25))
    flips = RNG.random(len(bits)) < ber
    bits[flips] ^= 1
    return bits


def make_sample(scheme):
    data_len = int(RNG.integers(120, 601))
    data = RNG.integers(0, 2, size=data_len, dtype=np.int8)
    snr = float(RNG.choice([-2, 0, 2, 4, 6, 8, 10, 12, 15, 18, 20]))

    if scheme == "No_FEC":
        encoded = data

    elif scheme == "Hamming_74":
        encoded = hamming74_encode(data)

    elif scheme == "Repetition_3":
        encoded = repetition_encode(data, 3)

    elif scheme == "Convolutional_1_2":
        encoded = convolutional_encode(data)

    else:
        raise ValueError(scheme)

    noisy = add_bit_errors(encoded, snr)
    features = extract_features(noisy)

    row = {name: features[name] for name in FEATURE_NAMES}
    row["scheme"] = scheme
    row["snr_db"] = snr
    return row


def main(samples_per_class=2500):
    out_dir = ROOT / "dataset"
    out_dir.mkdir(parents=True, exist_ok=True)

    schemes = [
        "No_FEC",
        "Hamming_74",
        "Repetition_3",
        "Convolutional_1_2",
    ]

    rows = []
    for scheme in schemes:
        for _ in range(samples_per_class):
            rows.append(make_sample(scheme))

    df = pd.DataFrame(rows)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    path = out_dir / "fec_dataset.csv"
    df.to_csv(path, index=False)

    print(f"Generated {len(df):,} samples")
    print(df["scheme"].value_counts())
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
