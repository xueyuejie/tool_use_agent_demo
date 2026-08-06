import './SessionBar.css'

function SessionBar({ sessionId, onSessionIdChange, useStream, onStreamToggle, onClear }) {
  return (
    <div className="session-bar">
      <div className="session-field">
        <label>Session ID</label>
        <input
          type="text"
          placeholder="自动生成"
          value={sessionId}
          onChange={(e) => onSessionIdChange(e.target.value)}
          className="session-input"
        />
      </div>
      <label className="stream-toggle">
        <input
          type="checkbox"
          checked={useStream}
          onChange={(e) => onStreamToggle(e.target.checked)}
        />
        <span>SSE 流式</span>
      </label>
      <button className="clear-btn" onClick={onClear}>
        清空
      </button>
    </div>
  )
}

export default SessionBar
