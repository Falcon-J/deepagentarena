from app.domain import Signal
from app.strategies.registry import STRATEGIES, build_agent_configs


def test_all_fifteen_agents_produce_typed_signals(snapshot):
    agents = build_agent_configs()
    assert len(agents) == 15
    results = []
    for agent in agents:
        signal, confidence, reason = STRATEGIES[agent.strategy].evaluate(snapshot, agent)
        results.append(signal)
        assert signal in Signal
        assert 0 <= confidence <= 1
        assert reason
    assert len(results) == 15
