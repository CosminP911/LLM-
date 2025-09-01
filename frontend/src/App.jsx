import React, { useRef, useState } from 'react'

const API = import.meta.env.VITE_API_BASE || 'http://localhost:8000'

export default function App() {
  const [question, setQuestion] = useState('Vreau o carte despre prietenie si magie')
  const [answer, setAnswer]   = useState('')
  const [title, setTitle]     = useState('')
  const [imageData, setImageData] = useState(null)
  const [genImage, setGenImage]   = useState(false)
  const [loading, setLoading]     = useState(false)

  
  const audioRef = useRef(null)
  const [isRecording, setIsRecording] = useState(false)
  const mediaRecorderRef = useRef(null)
  const chunksRef = useRef([])

 const ask = async () => {
  if (!question.trim()) return;
  setLoading(true);
  setAnswer(""); setTitle(""); setImageData(null);

  try {
    const resp = await fetch(`${API}/api/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, gen_image: genImage }),
    });

    // validează tipul răspunsului
    const ct = resp.headers.get("content-type") || "";
    let data = null;
    if (ct.includes("application/json")) {
      data = await resp.json();
    } else {
      const text = await resp.text();
      throw new Error(`Unexpected response (${resp.status}): ${text.slice(0,120)}`);
    }

    // protecție dacă serverul a întors null/altceva
    const obj = (data && typeof data === "object") ? data : {};
    setAnswer(obj.answer || "");
    setTitle(obj.title || "");
    if (obj.image_base64) setImageData(obj.image_base64);
    if (obj.image_error) console.warn("Image error:", obj.image_error);
    if (obj.image_disabled) console.info("Image generation is disabled by backend.");
  } catch (e) {
    console.error(e);
    alert("Eroare la /api/ask: " + e.message);
  } finally {
    setLoading(false);
  }
};
  const playTTS = async () => {
    if (!answer) return
    try {
      const form = new FormData()
      form.append('text', answer)
      const resp = await fetch(`${API}/api/tts`, { method: 'POST', body: form })
      if (!resp.ok) {
        const e = await resp.json().catch(()=>({error:'TTS error'}))
        alert(e.error || 'TTS a e?uat'); return
      }
      const blob = await resp.blob()
      const url = URL.createObjectURL(blob)
      audioRef.current.src = url
      audioRef.current.play()
    } catch (e) {
      alert('Eroare la /api/tts: ' + e.message)
    }
  }

  const startRec = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      const mr = new MediaRecorder(stream)
      chunksRef.current = []
      mr.ondataavailable = e => e.data.size && chunksRef.current.push(e.data)
      mr.onstop = async () => {
        const blob = new Blob(chunksRef.current, { type: 'audio/webm' })
        const form = new FormData()
        form.append('file', blob, 'voice.webm')
        const resp = await fetch(`${API}/api/stt`, { method: 'POST', body: form })
        const data = await resp.json()
        if (data.text) { setQuestion(data.text); setTimeout(ask,0) }
        if (data.image_error) console.warn('Image error:', data.image_error);
      }
      mediaRecorderRef.current = mr
      mr.start(); setIsRecording(true)
    } catch (e) {
      alert('Nu pot accesa microfonul: ' + e.message)
    }
  }

  const stopRec = () => {
    if (mediaRecorderRef.current) {
      mediaRecorderRef.current.stop()
      mediaRecorderRef.current.stream.getTracks().forEach(t => t.stop())
      setIsRecording(false)
    }
  }

  return (
    <div className="page">
      <main className="container">
        <header className="header">
          <h1>Smart Librarian</h1>
          <p className="subtitle"></p>
        </header>

        <section className="toolbar">
          <label className="checkbox">
            <input type="checkbox" checked={genImage} onChange={e=>setGenImage(e.target.checked)} />
            <span>Genereaza imagine</span>
          </label>

          <div className="mic">
            {!isRecording
              ? <button className="btn" onClick={startRec}>Start</button>
              : <button className="btn btn-secondary" onClick={stopRec}>Stop</button>}
          </div>
        </section>

        <section>
          <textarea className="textarea" rows="4" value={question}
                    onChange={e=>setQuestion(e.target.value)} placeholder="Intreaba..." />
          <div className="row">
            <button className="btn btn-primary" onClick={ask} disabled={loading}>
              {loading ? 'Se cauta...' : 'Cere recomandare'}
            </button>
            <button className="btn" onClick={playTTS} disabled={!answer}>Asculta raspuns</button>
            <audio ref={audioRef} controls className="audio" />
          </div>
        </section>

        {answer && (
          <section className="card">
            <h3>Raspuns</h3>
            <div className="answer">{answer}</div>
            {title && <p className="muted"><strong>Titlu recomandat:</strong> {title}</p>}
            {imageData && <img className="cover" src={imageData} alt="Imagine generata" />}
          </section>
        )}

        <footer className="footer">
          <span className="muted"><code></code></span>
        </footer>
      </main>
    </div>
  )
}
