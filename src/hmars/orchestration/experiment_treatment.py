"""Reproducible chapter-three treatment and role-ablation configuration."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from hmars.core.enums import AgentRole
from hmars.core.models import HmarsBaseModel


TreatmentId = Literal["M0", "M1", "M2", "M3", "M4"]
DebateTreatmentId = Literal["G0", "G1", "G2", "G3", "G4", "G5"]

ALL_AGENT_ROLES = tuple(role.value for role in AgentRole)
RESEARCH_CANDIDATE_STRATEGIES = (
    "nearest_greedy",
    "auction_based",
    "ortools_cp_sat",
    "game_balanced",
    "deadline_aware",
    "energy_reserve",
    "minmax_load",
    "local_search_repair",
)


class ExperimentTreatment(HmarsBaseModel):
    """Frozen, artifact-serializable execution treatment for paired experiments."""

    treatment_id: TreatmentId
    debate_treatment_id: DebateTreatmentId = "G5"
    enabled_candidate_strategies: tuple[str, ...] = RESEARCH_CANDIDATE_STRATEGIES
    enabled_agent_roles: tuple[str, ...] = ALL_AGENT_ROLES
    multi_candidate_evaluation: bool = True
    optimization_advisor_enabled: bool = True
    parameter_validator_enabled: bool = True
    directive_execution_enabled: bool = True
    structural_actions_enabled: bool = False
    regeneration_enabled: bool = True
    freeze_evaluation_weights: bool = True
    evaluate_all_candidates: bool = True
    strict_solver: bool = True
    strict_role_ablation: bool = True
    max_optimization_rounds: int = Field(default=1, ge=0, le=20)
    ablated_agent_roles: tuple[str, ...] = ()
    # Research runners bind these values explicitly from the preregistered
    # energy contract.  Interactive presets keep the existing production
    # defaults until an explicit contract is supplied.
    baseline_charging_parameters: dict[str, Any] = Field(default_factory=dict)
    movement_energy_rate_per_edge: float = Field(default=0.2, ge=0.0)

    @classmethod
    def preset(
        cls,
        treatment_id: TreatmentId,
        *,
        ablate_roles: tuple[str, ...] = (),
        debate_treatment_id: DebateTreatmentId | None = None,
    ) -> "ExperimentTreatment":
        """Create M0--M4 with one shared candidate and evaluation budget."""

        values: dict[str, Any] = {
            "treatment_id": treatment_id,
            "ablated_agent_roles": tuple(sorted(set(ablate_roles))),
        }
        if debate_treatment_id is not None:
            values["debate_treatment_id"] = debate_treatment_id
        if treatment_id == "M0":
            values.update(
                debate_treatment_id=debate_treatment_id or "G0",
                enabled_agent_roles=(),
                multi_candidate_evaluation=False,
                optimization_advisor_enabled=False,
                directive_execution_enabled=False,
                structural_actions_enabled=False,
                regeneration_enabled=False,
                max_optimization_rounds=0,
            )
        elif treatment_id == "M1":
            values.update(
                enabled_agent_roles=(AgentRole.DISPATCHER.value,),
                # M1 is the pure single-agent treatment: Dispatcher may issue
                # parameter directives and structural actions, but no separate
                # OptimizationAdvisor is allowed to contribute.
                optimization_advisor_enabled=False,
                directive_execution_enabled=True,
                structural_actions_enabled=True,
                regeneration_enabled=True,
                max_optimization_rounds=1,
            )
        elif treatment_id == "M2":
            values.update(
                optimization_advisor_enabled=False,
                directive_execution_enabled=False,
                structural_actions_enabled=False,
                regeneration_enabled=False,
                max_optimization_rounds=0,
            )
        elif treatment_id == "M3":
            values.update(structural_actions_enabled=False)
        else:
            values.update(structural_actions_enabled=True)

        # Debate ablations are cumulative production treatments, not labels
        # applied after a full G5 run.  G0--G3 stop after candidate selection;
        # G4 alone executes the generated compromise through OptimizationLoop;
        # G5 additionally retains the LLM advisor and Judge consumption.
        if debate_treatment_id in {"G0", "G1", "G2", "G3"}:
            values.update(
                optimization_advisor_enabled=False,
                directive_execution_enabled=False,
                structural_actions_enabled=False,
                regeneration_enabled=False,
                max_optimization_rounds=0,
            )
        elif debate_treatment_id == "G4":
            values.update(optimization_advisor_enabled=False)

        ablated = set(values["ablated_agent_roles"])
        if "optimization_advisor" in ablated:
            values["optimization_advisor_enabled"] = False
        if "parameter_validator" in ablated:
            # A validator ablation is fail-closed: external directives and
            # structural actions are observed but never applied unchecked.
            values["parameter_validator_enabled"] = False
            values["directive_execution_enabled"] = False
            values["structural_actions_enabled"] = False
        treatment = cls(**values)
        if not treatment.ablated_agent_roles:
            return treatment
        return treatment.model_copy(
            update={
                "enabled_agent_roles": tuple(
                    role
                    for role in treatment.enabled_agent_roles
                    if role not in treatment.ablated_agent_roles
                )
            }
        )

    def to_profile(self) -> dict[str, Any]:
        """Translate the treatment into ToolChain/OptimizationLoop controls."""

        return {
            "experiment_treatment": self.model_dump(mode="json"),
            "strategies": list(self.enabled_candidate_strategies),
            "evaluate_all_candidates": self.evaluate_all_candidates,
            "enable_ortools": True,
            "strict_solver": self.strict_solver,
            "strict_role_ablation": self.strict_role_ablation,
            "freeze_evaluation_weights": self.freeze_evaluation_weights,
            "directive_execution_enabled": self.directive_execution_enabled,
            "structural_actions_enabled": self.structural_actions_enabled,
            "regeneration_enabled": self.regeneration_enabled,
            "charging_parameters": dict(self.baseline_charging_parameters),
            "low_battery_threshold": self.baseline_charging_parameters.get(
                "low_battery_threshold"
            ),
            "movement_energy_rate_per_edge": float(
                self.movement_energy_rate_per_edge
            ),
        }


def normalize_experiment_treatment(
    value: ExperimentTreatment | dict[str, Any] | str | None,
) -> ExperimentTreatment | None:
    """Accept a preset id or persisted treatment without changing production defaults."""

    if value is None:
        return None
    if isinstance(value, ExperimentTreatment):
        return value
    if isinstance(value, str):
        return ExperimentTreatment.preset(value)  # type: ignore[arg-type]
    return ExperimentTreatment(**value)


class ExperimentAblatedAgent:
    """No-op graph participant proving that a role was disabled before execution."""

    def __init__(self, agent_name: str, role: str):
        self.agent_name = agent_name
        self.role = role

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        """Record an observed skip without calling an LLM or publishing an opinion."""

        metadata = state.setdefault("metadata", {})
        observed = metadata.setdefault("observed_role_ablation", {})
        observed[self.role] = "skipped_before_agent_execution"
        state.setdefault("agent_llm_sources", {})[self.agent_name] = (
            "disabled_by_experiment_treatment"
        )
        from hmars.orchestration.graph_state import append_event

        return append_event(
            state,
            "experiment_role_ablation",
            f"{self.agent_name} disabled by experiment treatment.",
            {"agent_name": self.agent_name, "role": self.role},
        )
