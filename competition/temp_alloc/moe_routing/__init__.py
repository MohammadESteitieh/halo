"""Internal Wisdom of Crowds via persistent MoE expert routing perturbation."""

from competition.temp_alloc.moe_routing.analysis import (
    GateCheck,
    PilotEvaluationReport,
    evaluate_pilot_records,
    render_pilot_markdown,
)
from competition.temp_alloc.moe_routing.router_hook import (
    DiscoveredRouter,
    MoERoutingHookManager,
    RoutingPerturbationConfig,
    compute_agent_layer_seed,
    compute_expert_jaccard_distance,
    discover_moe_routers,
    mean_pairwise_jaccard,
)

__all__ = [
    "DiscoveredRouter",
    "GateCheck",
    "MoERoutingHookManager",
    "PilotEvaluationReport",
    "RoutingPerturbationConfig",
    "compute_agent_layer_seed",
    "compute_expert_jaccard_distance",
    "discover_moe_routers",
    "evaluate_pilot_records",
    "mean_pairwise_jaccard",
    "render_pilot_markdown",
]
