import numpy as np

from app.core.fec_codes import (
    hamming74_decode,
    repetition_decode,
    convolutional_viterbi_decode,
)


def bits_to_text(bits):
    """
    Convert recovered bits into UTF-8/ASCII text.
    """
    bits = np.asarray(bits, dtype=np.int8)

    usable = len(bits) - (len(bits) % 8)

    if usable < 8:
        return ""

    data = bits[:usable].reshape(-1, 8)

    byte_values = []

    for byte in data:
        value = 0

        for bit in byte:
            value = (value << 1) | int(bit)

        byte_values.append(value)

    raw = bytes(byte_values)

    try:
        return raw.decode("utf-8").rstrip("\x00")
    except UnicodeDecodeError:
        return raw.decode("latin-1").rstrip("\x00")


def text_quality(text):
    """
    Estimate whether decoded bits look like human-readable text.
    """
    if not text:
        return 0.0

    printable = sum(
        1 for c in text
        if c.isprintable() or c in "\r\n\t"
    )

    return round(
        printable / len(text) * 100,
        2
    )


def decode_signal(bits, scheme):

    bits = np.asarray(
        bits,
        dtype=np.int8
    )

    # -------------------------
    # Hamming (7,4)
    # -------------------------

    if scheme == "Hamming_74":

        decoded, corrected = hamming74_decode(bits)

        text = bits_to_text(decoded)

        return decoded, {
            "decoder": "Hamming (7,4) syndrome decoder",
            "corrected_bits": int(corrected),
            "decoded_text": text,
            "text_quality": text_quality(text),
        }

    # -------------------------
    # Repetition 3
    # -------------------------

    if scheme == "Repetition_3":

        decoded = repetition_decode(
            bits,
            repeat=3
        )

        text = bits_to_text(decoded)

        return decoded, {
            "decoder": "3x majority-vote repetition decoder",
            "corrected_bits": None,
            "decoded_text": text,
            "text_quality": text_quality(text),
        }

    # -------------------------
    # Convolutional
    # -------------------------

    if scheme == "Convolutional_1_2":

        decoded = convolutional_viterbi_decode(bits)

        text = bits_to_text(decoded)

        return decoded, {
            "decoder": "Rate-1/2 Viterbi decoder, K=3",
            "corrected_bits": None,
            "decoded_text": text,
            "text_quality": text_quality(text),
        }

    # -------------------------
    # No FEC
    # -------------------------

    decoded = bits.copy()

    text = bits_to_text(decoded)

    return decoded, {
        "decoder": "No-FEC / pass-through",
        "corrected_bits": 0,
        "decoded_text": text,
        "text_quality": text_quality(text),
    }