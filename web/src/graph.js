const strategyOrder = ['momentum', 'trend', 'mean_reversion', 'volatility', 'risk'];
const profileOrder = ['conservative', 'balanced', 'aggressive'];

function pretty(value) {
  return value.split('_').map((part) => part[0].toUpperCase() + part.slice(1)).join(' ');
}

export function createGraph(run) {
  const nodes = [
    {
      id: 'request',
      type: 'arena',
      position: { x: 0, y: 350 },
      data: {
        kind: 'request',
        title: run.symbol,
        subtitle: `${run.data_mode} · ${run.provider}`,
        status: 'COMPLETED',
        hasTarget: false,
      },
    },
    {
      id: 'snapshot',
      type: 'arena',
      position: { x: 250, y: 350 },
      data: {
        kind: 'snapshot',
        title: 'Market snapshot',
        subtitle: run.snapshot_hash ? run.snapshot_hash.slice(0, 12) : 'Persisting',
        status: run.snapshot_hash ? 'COMPLETED' : 'PENDING',
      },
    },
  ];

  const edges = [{ id: 'request-snapshot', source: 'request', target: 'snapshot' }];

  run.agents.forEach((agent) => {
    const strategyIndex = strategyOrder.indexOf(agent.strategy);
    const profileIndex = profileOrder.indexOf(agent.profile);
    const y = strategyIndex * 190 + profileIndex * 55;
    nodes.push({
      id: agent.agent_id,
      type: 'arena',
      position: { x: 520 + profileIndex * 240, y },
      data: {
        kind: 'agent',
        title: pretty(agent.strategy),
        subtitle: agent.agent_id,
        profile: agent.profile,
        status: agent.status,
        signal: agent.signal,
        confidence: agent.confidence,
        latencyMs: agent.latency_ms,
        reason: agent.reason,
        error: agent.error_message,
      },
    });
    edges.push({ id: `snapshot-${agent.agent_id}`, source: 'snapshot', target: agent.agent_id, animated: agent.status === 'RUNNING' });
    edges.push({ id: `${agent.agent_id}-aggregator`, source: agent.agent_id, target: 'aggregator', animated: agent.status === 'RUNNING' });
  });

  nodes.push({
    id: 'aggregator',
    type: 'arena',
    position: { x: 1300, y: 350 },
    data: {
      kind: 'aggregator',
      title: run.final_decision || 'Aggregator',
      subtitle: run.final_score == null ? 'Waiting for quorum' : `Score ${run.final_score}`,
      status: run.status === 'COMPLETED' ? 'COMPLETED' : run.status === 'FAILED' ? 'FAILED' : run.status,
      error: run.error_message,
      hasSource: Boolean(run.analyst),
    },
  });

  if (run.analyst) {
    const review = run.analyst;
    const grounding = review.grounding;
    nodes.push({
      id: 'analyst',
      type: 'arena',
      position: { x: 1560, y: 350 },
      data: {
        kind: 'analyst',
        title: review.signal ? `LLM: ${review.signal}` : 'LLM analyst',
        subtitle: grounding
          ? `Grounded ${grounding.grounded}/${grounding.total} · confidence ${review.confidence}`
          : review.model,
        status: review.status === 'COMPLETED' ? 'COMPLETED' : 'FAILED',
        reason: review.rationale,
        error: review.error_message,
        hasSource: false,
      },
    });
    edges.push({ id: 'aggregator-analyst', source: 'aggregator', target: 'analyst' });
  }

  return { nodes, edges };
}
