import { Handle, Position } from '@xyflow/react';

const labels = {
  PENDING: 'Pending',
  RUNNING: 'Running',
  COMPLETED: 'Completed',
  FAILED: 'Failed',
  TIMED_OUT: 'Timed out',
};

export default function FlowNode({ data }) {
  const isAgent = data.kind === 'agent';
  return (
    <div className={`flow-node status-${(data.status || 'PENDING').toLowerCase()}`}>
      {data.hasTarget !== false && <Handle type="target" position={Position.Left} />}
      <div className="node-header">
        <strong>{data.title}</strong>
        <span className="status-badge">{labels[data.status] || data.status}</span>
      </div>
      {data.subtitle && <div className="node-subtitle">{data.subtitle}</div>}
      {isAgent && (
        <dl>
          <div><dt>Profile</dt><dd>{data.profile}</dd></div>
          <div><dt>Signal</dt><dd>{data.signal || '—'}</dd></div>
          <div><dt>Confidence</dt><dd>{data.confidence || '—'}</dd></div>
          <div><dt>Latency</dt><dd>{data.latencyMs == null ? '—' : `${data.latencyMs} ms`}</dd></div>
        </dl>
      )}
      {data.reason && <p className="node-reason">{data.reason}</p>}
      {data.error && <p className="node-error">{data.error}</p>}
      {data.hasSource !== false && <Handle type="source" position={Position.Right} />}
    </div>
  );
}
