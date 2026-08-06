import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Background,
  Controls,
  MiniMap,
  ReactFlow,
  useEdgesState,
  useNodesState,
} from '@xyflow/react';
import FlowNode from './FlowNode.jsx';
import { createGraph } from './graph.js';

const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';
const WS_BASE = import.meta.env.VITE_WS_BASE_URL || 'ws://localhost:8000';
const nodeTypes = { arena: FlowNode };

function newRequestId() {
  return `web_${crypto.randomUUID()}`;
}

export default function App() {
  const [symbol, setSymbol] = useState('AMZN');
  const [mode, setMode] = useState('SYNTHETIC');
  const [provider, setProvider] = useState('synthetic');
  const [sessionId, setSessionId] = useState(() => `session_${crypto.randomUUID()}`);
  const [apiKey, setApiKey] = useState('');
  const [run, setRun] = useState(null);
  const [connection, setConnection] = useState('idle');
  const [message, setMessage] = useState('Start a run to render backend-owned state.');
  const [explanation, setExplanation] = useState(null);
  const [nodes, setNodes, onNodesChange] = useNodesState([]);
  const [edges, setEdges, onEdgesChange] = useEdgesState([]);
  const socketRef = useRef(null);
  const lastSequenceRef = useRef(0);
  const appliedSequenceRef = useRef(0);

  const syncGraph = useCallback((nextRun) => {
    if (nextRun.last_sequence < appliedSequenceRef.current) return;
    appliedSequenceRef.current = nextRun.last_sequence;
    lastSequenceRef.current = Math.max(lastSequenceRef.current, nextRun.last_sequence);
    const graph = createGraph(nextRun);
    setNodes(graph.nodes);
    setEdges(graph.edges);
    setRun(nextRun);
  }, [setEdges, setNodes]);

  const loadRun = useCallback(async (runId) => {
    const response = await fetch(`${API_BASE}/runs/${runId}`);
    if (!response.ok) throw new Error(await response.text());
    const body = await response.json();
    syncGraph(body);
    return body;
  }, [syncGraph]);

  const connectSocket = useCallback((runId) => {
    if (socketRef.current) socketRef.current.close();
    const socket = new WebSocket(`${WS_BASE}/runs/${runId}/events/ws?after_sequence=${lastSequenceRef.current}`);
    socketRef.current = socket;
    setConnection('connecting');

    socket.onopen = () => setConnection('connected');
    socket.onmessage = async (messageEvent) => {
      const event = JSON.parse(messageEvent.data);
      lastSequenceRef.current = event.sequence;
      setMessage(`${event.sequence}: ${event.event_type} · ${event.node_id}`);
      await loadRun(runId);
      if (event.event_type === 'run_completed' || event.event_type === 'run_failed') {
        const explainResponse = await fetch(`${API_BASE}/runs/${runId}/explain`);
        if (explainResponse.ok) setExplanation(await explainResponse.json());
      }
    };
    socket.onclose = () => setConnection('closed');
    socket.onerror = () => setConnection('error');
  }, [loadRun]);

  useEffect(() => {
    const runId = new URLSearchParams(window.location.search).get('run');
    if (!runId) return undefined;
    loadRun(runId)
      .then(() => connectSocket(runId))
      .catch((error) => setMessage(error.message));
    return () => socketRef.current?.close();
  }, [connectSocket, loadRun]);

  async function saveCredential() {
    const response = await fetch(`${API_BASE}/sessions/${sessionId}/credentials`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ provider, api_key: apiKey }),
    });
    if (!response.ok) throw new Error(await response.text());
    setApiKey('');
    setMessage(`Credential stored in API process memory for ${provider}.`);
  }

  async function startRun() {
    setExplanation(null);
    setMessage('Persisting snapshot and run...');
    const response = await fetch(`${API_BASE}/runs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        symbol,
        client_request_id: newRequestId(),
        data_mode: mode,
        provider,
        session_id: mode === 'LIVE' ? sessionId : null,
      }),
    });
    if (!response.ok) throw new Error(await response.text());
    const created = await response.json();
    window.history.replaceState({}, '', `?run=${encodeURIComponent(created.run_id)}`);
    const current = await loadRun(created.run_id);
    connectSocket(created.run_id);
    setMessage(`Run ${current.run_id} created. The worker owns execution.`);
  }

  async function verifyReplay() {
    if (!run) return;
    const response = await fetch(`${API_BASE}/runs/${run.run_id}/replay`);
    const body = await response.json();
    setMessage(body.matches ? 'Replay verified: stored and recalculated decisions match.' : 'Replay mismatch detected.');
  }

  const completed = useMemo(
    () => run?.agents.filter((agent) => ['COMPLETED', 'FAILED', 'TIMED_OUT'].includes(agent.status)).length || 0,
    [run],
  );

  return (
    <main>
      <header>
        <div>
          <p className="eyebrow">Backend-owned execution graph</p>
          <h1>DeepAgentArena</h1>
          <p>Every node is reconstructed from PostgreSQL and updated only after durable backend events.</p>
        </div>
        <div className={`connection ${connection}`}>{connection}</div>
      </header>

      <section className="controls-panel">
        <label>Symbol<input value={symbol} onChange={(event) => setSymbol(event.target.value.toUpperCase())} /></label>
        <label>Data mode<select value={mode} onChange={(event) => {
          const next = event.target.value;
          setMode(next);
          setProvider(next === 'SYNTHETIC' ? 'synthetic' : 'alpha_vantage');
        }}><option value="SYNTHETIC">Synthetic</option><option value="LIVE">Live</option></select></label>
        <label>Provider<select value={provider} onChange={(event) => setProvider(event.target.value)} disabled={mode === 'SYNTHETIC'}><option value="synthetic">Synthetic</option><option value="alpha_vantage">Alpha Vantage</option><option value="twelve_data">Twelve Data</option></select></label>
        {mode === 'LIVE' && <>
          <label>Session ID<input value={sessionId} onChange={(event) => setSessionId(event.target.value)} /></label>
          <label>API key<input type="password" value={apiKey} onChange={(event) => setApiKey(event.target.value)} /></label>
          <button type="button" className="secondary" onClick={() => saveCredential().catch((error) => setMessage(error.message))}>Store credential</button>
        </>}
        <button type="button" onClick={() => startRun().catch((error) => setMessage(error.message))}>Start real run</button>
        <button type="button" className="secondary" disabled={!run || run.status !== 'COMPLETED'} onClick={() => verifyReplay().catch((error) => setMessage(error.message))}>Verify replay</button>
      </section>

      <section className="metrics">
        <div><span>Run</span><strong>{run?.run_id || '—'}</strong></div>
        <div><span>Status</span><strong>{run?.status || '—'}</strong></div>
        <div><span>Terminal agents</span><strong>{completed} / 15</strong></div>
        <div><span>Decision</span><strong>{run?.final_decision || '—'}</strong></div>
      </section>

      <p className="event-message" aria-live="polite">{message}</p>

      <section className="flow-shell">
        <ReactFlow
          nodes={nodes}
          edges={edges}
          nodeTypes={nodeTypes}
          onNodesChange={onNodesChange}
          onEdgesChange={onEdgesChange}
          fitView
          minZoom={0.25}
          maxZoom={1.5}
        >
          <Background />
          <MiniMap />
          <Controls />
        </ReactFlow>
      </section>

      {explanation && (
        <section className="explanation">
          <h2>Auditable calculation</h2>
          <p>{explanation.formula}</p>
          <div className="table-wrap"><table><thead><tr><th>Agent</th><th>Signal</th><th>Confidence</th><th>Weight</th><th>Contribution</th></tr></thead><tbody>{explanation.contributions.map((item) => <tr key={item.agent_id}><td>{item.agent_id}</td><td>{item.signal}</td><td>{item.confidence}</td><td>{item.strategy_weight}</td><td>{item.contribution}</td></tr>)}</tbody></table></div>
        </section>
      )}
    </main>
  );
}
