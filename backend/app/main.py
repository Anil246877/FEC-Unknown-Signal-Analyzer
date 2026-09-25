
from pathlib import Path
import re
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.core.features import extract_features
from app.core.fec_detector import detect_fec
from app.core.decoder import decode_signal

app = FastAPI(
    title="FEC Unknown Signal Analyzer",
    description="Identification and extraction of FEC schemes from unknown demodulated signals.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def parse_bits(content: bytes):
    text = content.decode("utf-8", errors="ignore")
    tokens = re.findall(r"\b[01]\b", text)
    if not tokens:
        # Also support compact strings such as 01010101
        compact = re.sub(r"[^01]", "", text)
        tokens = list(compact)
    bits = np.asarray([int(x) for x in tokens], dtype=np.int8)
    return bits


@app.get("/")
def root():
    return {"message": "FEC Signal Analyzer API", "version": "2.0.0"}


@app.get("/api/health")
def health():
    return {"status": "healthy", "model_ready": Path("app/models/fec_model.pkl").exists()}


@app.post("/api/analyze")
async def analyze_signal(file: UploadFile = File(...)):
    content = await file.read()
    bits = parse_bits(content)

    if len(bits) < 30:
        raise HTTPException(
            status_code=400,
            detail="Please upload at least 30 demodulated bits for reliable analysis."
        )

    features = extract_features(bits)
    detection = detect_fec(features)

    decoded, decode_info = decode_signal(bits, detection["detected_scheme"])

    return {
        "success": True,
        "filename": file.filename,
        "number_of_bits": int(len(bits)),
        "features": features,
        "detection": detection,
        "decoding": {
            **decode_info,
            "decoded_bit_count": int(len(decoded)),
            "decoded_preview": "".join(
                map(str, decoded[:256].tolist())
                ),
                },
    }
