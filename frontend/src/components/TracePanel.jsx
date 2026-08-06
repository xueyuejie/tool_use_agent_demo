import './TracePanel.css'

function TracePanel({ traces }) {
  return (
    <div className="trace-panel">
      <div className="trace-header">
        <h2>Trace 调试</h2>
        <span className="trace-count">{traces.length} 条记录</span>
      </div>
      <div className="trace-list">
        {traces.length === 0 && <div className="trace-empty">暂无工具调用记录</div>}
        {traces.map((trace, i) => (
          <div key={i} className={`trace-item ${trace.success ? 'success' : 'fail'}`}>
            <div className="trace-item-header">
              <span className="trace-tool">#{i + 1} {trace.tool}</span>
              <span className={`trace-badge ${trace.success ? 'success' : 'fail'}`}>
                {trace.success ? '✓ 成功' : '✗ 失败'}
              </span>
            </div>
            <div className="trace-item-body">
              <div className="trace-row">
                <span className="trace-label">参数</span>
                <code className="trace-code">{JSON.stringify(trace.args, null, 2)}</code>
              </div>
              {trace.result && (
                <div className="trace-row">
                  <span className="trace-label">结果</span>
                  <code className="trace-code">{JSON.stringify(trace.result, null, 2)}</code>
                </div>
              )}
              {trace.error && (
                <div className="trace-row">
                  <span className="trace-label">错误</span>
                  <code className="trace-code error">{trace.error}</code>
                </div>
              )}
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}

export default TracePanel
