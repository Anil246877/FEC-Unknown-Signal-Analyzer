
# FEC Unknown Signal Analyzer v2

This version improves the prototype into a complete VS Code project with:

- Synthetic noisy FEC dataset generation
- Feature extraction
- Random Forest FEC classifier
- Hamming (7,4) decoder
- 3x repetition decoder
- Rate-1/2 convolutional Viterbi decoder
- FastAPI REST backend
- React/Vite modern dashboard
- Confidence chart and decoded-bit output

## Run backend

```powershell
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python training\generate_dataset.py
python training\train_model.py
uvicorn app.main:app --reload
```

## Run frontend

Open a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Then open the Vite URL shown in the terminal.

## Input

Upload a TXT/CSV/LOG containing a demodulated binary stream. Example:

```text
1,0,1,1,0,0,1,0,1,1,0,1,...
```

For reliable classification use at least 30 bits; several hundred bits is preferable.
