
import React, { useMemo, useState } from "react";
import axios from "axios";
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid
} from "recharts";

const API = "http://127.0.0.1:8000";

function App() {
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

const detection = result?.detection || null;

const chartData = useMemo(() => {
  if (!result?.detection?.candidates) return [];

  return result.detection.candidates.map((x) => ({
    name: String(x.scheme || "Unknown").replaceAll("_", " "),
    confidence: Number(x.confidence || 0),
  }));
}, [result]);

  async function analyze() {
    if (!file) {
      setError("Choose a CSV or TXT demodulated bitstream first.");
      return;
    }

    setBusy(true);
    setError("");
    setResult(null);

    const body = new FormData();
    body.append("file", file);

    try {
      const { data } = await axios.post(`${API}/api/analyze`, body);
      setResult(data);
    } catch (e) {
      setError(e.response?.data?.detail || "Could not connect to the FastAPI backend.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="app">
      <header className="topbar">
        <div>
          <div className="eyebrow">SIGNAL INTELLIGENCE LAB</div>
          <h1>FEC Signal Analyzer</h1>
          <p>Identify and extract Forward Error Correction from unknown demodulated signals.</p>
        </div>
        <div className="status"><span /> API ready</div>
      </header>

      <main>
        <section className="hero-grid">
          <div className="card upload-card">
            <div className="section-title">01 · Upload signal</div>
            <label className="dropzone">
              <input type="file" accept=".txt,.csv,.log" onChange={e => setFile(e.target.files?.[0] || null)} />
              <div className="upload-icon">↑</div>
              <strong>{file ? file.name : "Drop a demodulated bitstream here"}</strong>
              <span>TXT, CSV or LOG · minimum 30 bits</span>
            </label>
            <button onClick={analyze} disabled={busy}>
              {busy ? "Analyzing signal…" : "Analyze signal"}
            </button>
            {error && <div className="error">{error}</div>}
          </div>

          <div className="card method-card">
            <div className="section-title">02 · Analysis pipeline</div>
            <div className="pipeline">
              {["Preprocess", "Extract features", "Random Forest", "Decode"].map((x, i) =>
                <div className="pipe" key={x}><b>{String(i + 1).padStart(2, "0")}</b>{x}</div>
              )}
            </div>
            <div className="chips">
              <span>Entropy</span><span>Autocorrelation</span><span>Parity</span>
              <span>Code structure</span><span>Bit transitions</span>
            </div>
          </div>
        </section>
        
        {result?.success && detection && (
          <>
            <section className="result-banner">
              <div>
                <div className="eyebrow">DETECTION RESULT</div>
               <h2>
               {String(detection.detected_scheme || "Unknown FEC Scheme").replaceAll("_", " ")}
               </h2>
                <p>{result.filename} · {result.number_of_bits.toLocaleString()} input bits</p>
              </div>
              <div className="confidence">
                <strong>{detection.confidence ?? 0}%</strong>
                <span>confidence</span>
              </div>
            </section>

            <section className="stats">
             <div className="stat">
             <span>Entropy</span>
             <b>{Number(result.features?.entropy || 0).toFixed(4)}</b>
             </div>

              <div className="stat">
                 <span>Transition rate</span>
                 <b>{(Number(result.features?.transition_rate || 0) * 100).toFixed(1)}%</b>
                 </div>

              <div className="stat">
                 <span>Hamming validity</span>
                 <b>{(Number(result.features?.hamming74_validity || 0) * 100).toFixed(1)}%</b>
                 </div>

              <div className="stat">
                <span>Decoded bits</span>
                <b>{result.decoding?.decoded_bit_count ?? 0}</b>
                </div>


            </section>

            <section className="content-grid">
              <div className="card chart-card">
                <div className="section-title">Classifier candidates</div>
                <ResponsiveContainer width="100%" height={300}>
                  <BarChart data={chartData} layout="vertical" margin={{left: 30, right: 25}}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis type="number" domain={[0, 100]} />
                    <YAxis type="category" dataKey="name" width={130} />
                    <Tooltip />
                    <Bar dataKey="confidence" radius={[0, 6, 6, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>

              <div className="card decode-card">

  <div className="section-title">
    Decoded Output
  </div>

  <div className="decoder-name">
    {result.decoding?.decoder ||
      "Decoder information unavailable"}
  </div>

  <div className="human-output">

    <div className="output-label">
      HUMAN-READABLE MESSAGE
    </div>

    <div className="message">

      {result.decoding?.decoded_text
        ? result.decoding.decoded_text
        : "No readable text detected"}

    </div>

  </div>

  <div className="output-quality">

    <span>
      Text quality
      <b>
        {result.decoding?.text_quality ?? 0}%
      </b>
    </span>

    <span>
      Output bits
      <b>
        {result.decoding?.decoded_bit_count ?? 0}
      </b>
    </span>

    <span>
      Corrected
      <b>
        {result.decoding?.corrected_bits ?? "—"}
      </b>
    </span>

  </div>

  <details className="raw-bits">

    <summary>
      Show recovered binary
    </summary>

    <div className="bitbox">

      {result.decoding?.decoded_preview ||
        "No decoded bits"}

    </div>

  </details>

</div>

            </section>
          </>
        )}

        {!result && !busy && (
          <section className="empty card">
            <div className="radar">◉</div>
            <h2>Ready for signal analysis</h2>
            <p>Upload an unknown demodulated bitstream to identify its FEC structure and run the matching decoder.</p>
          </section>
        )}
      </main>
    </div>
  );
}

export default App;
