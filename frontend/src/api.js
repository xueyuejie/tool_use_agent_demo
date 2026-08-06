const API_BASE = import.meta.env.DEV ? '' : 'http://localhost:8000'

/**
 * 同步聊天接口
 */
export async function sendChatSync(message, sessionId) {
  const resp = await fetch(`${API_BASE}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message, session_id: sessionId || undefined }),
  })
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status}: ${await resp.text()}`)
  }
  return resp.json()
}

/**
 * SSE 流式聊天接口
 * 使用 fetch + ReadableStream 手动解析 SSE
 */
export async function sendChatStream(message, sessionId, onAttempt, onDone, onError) {
  const resp = await fetch(`${API_BASE}/chat/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message, session_id: sessionId || undefined }),
  })

  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status}: ${await resp.text()}`)
  }

  const reader = resp.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    const { done, value } = await reader.read()
    if (done) break

    buffer += decoder.decode(value, { stream: true })

    // SSE 以 \n\n 分隔事件
    const parts = buffer.split('\n\n')
    buffer = parts.pop() // 最后一段可能不完整

    for (const part of parts) {
      const event = parseSSE(part)
      if (!event) continue

      switch (event.eventType) {
        case 'status':
          // Agent 启动
          break
        case 'attempt':
          if (onAttempt) onAttempt(event.data)
          break
        case 'response':
          if (onDone) onDone(event.data)
          break
        case 'error':
          if (onError) onError(event.data)
          break
        default:
          break
      }
    }
  }
}

/**
 * 解析单条 SSE 事件
 */
function parseSSE(raw) {
  const lines = raw.split('\n')
  let eventType = ''
  let dataStr = ''

  for (const line of lines) {
    if (line.startsWith('event:')) {
      eventType = line.slice(6).trim()
    } else if (line.startsWith('data:')) {
      dataStr += line.slice(5).trim()
    }
  }

  if (!eventType && !dataStr) return null

  let data = {}
  if (dataStr) {
    try {
      data = JSON.parse(dataStr)
    } catch {
      data = { message: dataStr }
    }
  }

  return { eventType, data }
}
