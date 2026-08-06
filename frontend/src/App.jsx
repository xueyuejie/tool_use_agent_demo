import { useState, useRef, useCallback } from 'react'
import ChatPanel from './components/ChatPanel'
import TracePanel from './components/TracePanel'
import SessionBar from './components/SessionBar'
import { sendChatSync, sendChatStream } from './api'
import './App.css'

function App() {
  const [messages, setMessages] = useState([])
  const [traces, setTraces] = useState([])
  const [sessionId, setSessionId] = useState('')
  const [loading, setLoading] = useState(false)
  const [useStream, setUseStream] = useState(true)
  const scrollRef = useRef(null)

  const scrollToBottom = useCallback(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight
    }
  }, [])

  const handleSend = useCallback(
    async (text) => {
      if (!text.trim() || loading) return

      const userMsg = { role: 'user', content: text }
      setMessages((prev) => [...prev, userMsg])
      setLoading(true)

      try {
        if (useStream) {
          await sendChatStream(
            text,
            sessionId,
            (eventData) => {
              // onAttempt callback
              setTraces((prev) => [...prev, eventData])
            },
            (data) => {
              // onDone callback
              setMessages((prev) => [...prev, { role: 'assistant', content: data.response }])
              if (data.session_id) setSessionId(data.session_id)
              if (data.trace) setTraces(data.trace)
            },
            (err) => {
              // onError callback
              setMessages((prev) => [
                ...prev,
                { role: 'assistant', content: `[错误] ${err.message || '未知错误'}`, error: true },
              ])
            },
          )
        } else {
          const data = await sendChatSync(text, sessionId)
          setMessages((prev) => [...prev, { role: 'assistant', content: data.response }])
          if (data.session_id) setSessionId(data.session_id)
          setTraces(data.trace || [])
        }
      } catch (err) {
        setMessages((prev) => [
          ...prev,
          { role: 'assistant', content: `[请求失败] ${err.message}`, error: true },
        ])
      } finally {
        setLoading(false)
        setTimeout(scrollToBottom, 100)
      }
    },
    [loading, sessionId, useStream, scrollToBottom],
  )

  const handleClear = useCallback(() => {
    setMessages([])
    setTraces([])
    setSessionId('')
  }, [])

  return (
    <div className="app">
      <header className="app-header">
        <h1>Agent SSE 调试工具</h1>
        <SessionBar
          sessionId={sessionId}
          onSessionIdChange={setSessionId}
          useStream={useStream}
          onStreamToggle={setUseStream}
          onClear={handleClear}
        />
      </header>
      <main className="app-main">
        <div className="chat-section">
          <ChatPanel
            messages={messages}
            loading={loading}
            onSend={handleSend}
            scrollRef={scrollRef}
          />
        </div>
        <div className="trace-section">
          <TracePanel traces={traces} />
        </div>
      </main>
    </div>
  )
}

export default App
