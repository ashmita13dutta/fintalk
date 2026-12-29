import React, { useEffect, useRef, useState } from 'react'

const EXAMPLES = ['I spent 200 rupees on groceries', 'I received my salary of 30000 today', 'How much did I spend this month?', 'Delete the last transaction']

// Buttons that answer the question the engine is waiting on. The engine decides; these only type the answer.
function quickReplies(action) {
  if (action === 'ask_replace_or_new') return ['Change', 'New', 'Cancel']
  if (action === 'ask_choice') return ['1', '2', 'Cancel']
  if (action && action.startsWith('confirm_')) return ['Yes', 'No']
  if (action === 'created' || action === 'updated' || action === 'deleted') return ['Undo']
  return []
}

async function request(url, options) {
  const response = await fetch(url, options)
  const body = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(body.error || 'The request failed.')
  return body
}

export default function App() {
  const [state, setState] = useState(null)
  const [messages, setMessages] = useState([
    { from: 'app', text: 'Tell me what you spent or received, ask about it, or correct it.' },
  ])
  const [text, setText] = useState('')
  const [lastAction, setLastAction] = useState(null)
  const [busy, setBusy] = useState(false)
  const [mic, setMic] = useState('idle') // idle | recording | transcribing
  const [heard, setHeard] = useState(false)
  const recorder = useRef(null)
  const input = useRef(null)
  const end = useRef(null)

  useEffect(() => {
    request('/api/state').then(setState).catch(() => say('app', 'I cannot reach the FinTalk server.', true))
  }, [])
  useEffect(() => {
    // Braces matter: newer browsers return a promise here, and React would call it as the effect's cleanup.
    end.current?.scrollIntoView({ block: 'end' })
  }, [messages])

  function say(from, message, error = false) {
    setMessages((all) => [...all, { from, text: message, error }])
  }

  async function send(value) {
    const message = value.trim()
    if (!message || busy) return
    setBusy(true)
    setText('')
    setHeard(false)
    say('you', message)
    try {
      const result = await request('/api/message', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: message }),
      })
      say('app', result.reply)
      setLastAction(result.action)
      setState((old) => ({ ...result.state, speech: old?.speech }))
    } catch (error) {
      say('app', error.message, true)
    } finally {
      setBusy(false)
      input.current?.focus()
    }
  }

  async function toggleMic() {
    if (mic === 'recording') return recorder.current.stop()
    let stream
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true })
    } catch {
      return say('app', 'I could not use the microphone. Check the browser permission, or type instead.', true)
    }
    const chunks = []
    const rec = new MediaRecorder(stream)
    rec.ondataavailable = (event) => chunks.push(event.data)
    rec.onstop = async () => {
      stream.getTracks().forEach((track) => track.stop())
      setMic('transcribing')
      try {
        const blob = new Blob(chunks, { type: rec.mimeType || 'audio/webm' })
        const result = await request('/api/transcribe', { method: 'POST', headers: { 'Content-Type': blob.type }, body: blob })
        if (result.text) {
          // Never sent automatically: a misheard amount must be seen first.
          setText(result.text)
          setHeard(true)
          input.current?.focus()
        } else say('app', 'I did not hear anything. Please try again.', true)
      } catch (error) {
        say('app', error.message, true)
      } finally {
        setMic('idle')
      }
    }
    recorder.current = rec
    rec.start()
    setMic('recording')
  }

  return (
    <div className="page">
      <header>
        <div className="brand">
          <span className="logo" aria-hidden="true">₹</span>
          <div>
            <h1>FinTalk</h1>
            <p>Say it, check it, saved.</p>
          </div>
        </div>
        <span className="badge">Runs only on this computer</span>
      </header>

      <main>
        <section className="chat" aria-label="Conversation">
          <div className="log" role="log" aria-live="polite">
            {messages.map((m, i) => (
              <div key={i} className={`bubble ${m.from}${m.error ? ' error' : ''}`}>{m.text}</div>
            ))}
            <div ref={end} />
          </div>

          <div className="chips">
            {quickReplies(lastAction).map((q) => (
              <button key={q} className="chip answer" onClick={() => send(q)} disabled={busy}>{q}</button>
            ))}
            {messages.length === 1 &&
              EXAMPLES.map((q) => (
                <button key={q} className="chip" onClick={() => send(q)} disabled={busy}>{q}</button>
              ))}
          </div>

          {heard && <p className="heard">This is what I heard. Check the amount, edit if needed, then press Send.</p>}
          <form
            onSubmit={(event) => {
              event.preventDefault()
              send(text)
            }}
          >
            {state?.speech && (
              <button type="button" className={`mic ${mic}`} onClick={toggleMic} disabled={mic === 'transcribing' || busy}>
                {mic === 'recording' ? 'Stop' : mic === 'transcribing' ? 'Listening…' : 'Speak'}
              </button>
            )}
            <input
              ref={input}
              value={text}
              onChange={(event) => setText(event.target.value)}
              placeholder="I spent 120 on lunch"
              aria-label="What you want to say"
              maxLength={500}
              autoFocus
            />
            <button type="submit" className="send" disabled={busy || !text.trim()}>Send</button>
          </form>
        </section>

        <aside aria-label="Your money">
          <div className="totals">
            <Total label="Spent today" value={state?.spentToday} />
            <Total label={`Spent, ${state?.month ?? 'this month'}`} value={state?.spentMonth} />
            <Total label={`Received, ${state?.month ?? 'this month'}`} value={state?.receivedMonth} />
          </div>

          <div className="panel">
            <h2>Where it went this month</h2>
            {state?.categories.length ? (
              state.categories.map((c) => (
                <div className="bar" key={c.name}>
                  <span>{c.name}</span>
                  <div><i style={{ width: `${Math.max(4, c.share * 100)}%` }} /></div>
                  <b>{c.amount}</b>
                </div>
              ))
            ) : (
              <p className="empty">No expenses yet this month.</p>
            )}
          </div>

          <div className="panel entries">
            <h2>Recent entries</h2>
            {state?.entries.length ? (
              <ul>
                {state.entries.map((e) => (
                  <li key={e.id}>
                    <div>
                      <strong>{e.category || e.type}</strong>
                      <small>{[e.merchant, e.when].filter(Boolean).join(' · ')}</small>
                    </div>
                    <b className={e.type}>{e.type === 'income' ? '+' : '−'}{e.amount}</b>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="empty">Nothing recorded yet.</p>
            )}
          </div>
        </aside>
      </main>
    </div>
  )
}

function Total({ label, value }) {
  return (
    <div className="total">
      <span>{label}</span>
      <strong>{value ?? '…'}</strong>
    </div>
  )
}
