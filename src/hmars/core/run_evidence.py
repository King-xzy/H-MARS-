"""Run-scoped evidence, acceptance, and final-report contracts.

This module deliberately does not alter scheduling decisions.  It binds the
artifacts produced by one full run to one run identifier and resolves the final
system status from already-produced planning and execution evidence.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import Field

from hmars.core.models import HmarsBaseModel
from hmars.core.output_paths import resolve_output_path
from hmars.rag.serialization import to_jsonable
from hmars.utils.time_utils import utc_now_str


class RunEvidenceManifest(HmarsBaseModel):
    """Canonical index of evidence produced by exactly one full run."""

    run_id: str
    dataset_id: str
    dataset_hash: str
    config_hash: str
    execution_mode: str
    model: str | None = None
    created_at: str
    updated_at: str
    initial_candidate_plan_ids: list[str] = Field(default_factory=list)
    initial_best_plan_id: str | None = None
    judge_selected_candidate_id: str | None = None
    optimized_plan_ids: list[str] = Field(default_factory=list)
    adopted_optimized_plan_id: str | None = None
    simulation_initial_plan_id: str | None = None
    simulation_replan_plan_ids: list[str] = Field(default_factory=list)
    simulation_final_plan_id: str | None = None
    report_plan_id: str | None = None
    planning_quality_artifact: str | None = None
    simulation_quality_artifact: str | None = None
    final_acceptance_artifact: str | None = None
    a2a_messages_artifact: str | None = None
    a2a_opinions_artifact: str | None = None
    optimization_trace_artifact: str | None = None
    simulation_artifact: str | None = None
    runtime_conflict_artifact: str | None = None
    final_report_artifact: str | None = None
    planning_report_artifact: str | None = None
    llm_trace_artifact: str | None = None
    schedule_artifacts: list[str] = Field(default_factory=list)
    artifact_index: dict[str, str] = Field(default_factory=dict)
    planning_cycles: list[dict[str, Any]] = Field(default_factory=list)
    status: str = "created"
    missing_artifacts: list[str] = Field(default_factory=list)


class RunEvidenceStore:
    """Write and safely read evidence below ``outputs/runs/<run_id>``."""

    SUBDIRECTORIES = ("schedules", "agent_traces", "simulation", "reports", "metrics")

    def __init__(
        self,
        run_id: str,
        output_root: str | Path = "outputs",
        *,
        create: bool = True,
    ):
        run_id = str(run_id)
        if (
            not run_id
            or run_id in {".", ".."}
            or Path(run_id).name != run_id
            or "/" in run_id
            or "\\" in run_id
        ):
            raise ValueError("run_id must be one safe path segment")
        self.run_id = run_id
        self.output_root = resolve_output_path(output_root)
        self.run_dir = self.output_root / "runs" / self.run_id
        if create:
            for name in self.SUBDIRECTORIES:
                (self.run_dir / name).mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.run_dir / "run_manifest.json"

    def initialize(
        self,
        *,
        data_dir: str | Path,
        config: dict[str, Any],
        execution_mode: str,
        model: str | None,
    ) -> RunEvidenceManifest:
        """Create the one canonical manifest for this run.

        Re-entering with the same run identifier reads the existing manifest,
        so simulation-feedback execution updates the same evidence chain rather
        than creating a second run.
        """

        if self.manifest_path.exists():
            return self.load_manifest()
        now = utc_now_str()
        manifest = RunEvidenceManifest(
            run_id=self.run_id,
            dataset_id=Path(data_dir).name or str(data_dir),
            dataset_hash=hash_dataset(data_dir),
            config_hash=hash_payload(config),
            execution_mode=execution_mode,
            model=model,
            created_at=now,
            updated_at=now,
        )
        self.save_manifest(manifest)
        return manifest

    def load_manifest(self) -> RunEvidenceManifest:
        """Load this run's manifest without consulting any other run."""

        with self.manifest_path.open("r", encoding="utf-8") as file:
            return RunEvidenceManifest(**json.load(file))

    def save_manifest(self, manifest: RunEvidenceManifest) -> str:
        """Persist the canonical manifest path."""

        manifest.updated_at = utc_now_str()
        self._write_json_file(self.manifest_path, manifest.model_dump(mode="json"))
        return str(self.manifest_path)

    def update_manifest(self, **changes: Any) -> RunEvidenceManifest:
        """Update manifest fields and retain a single canonical file."""

        manifest = self.load_manifest()
        for key, value in changes.items():
            if key not in RunEvidenceManifest.model_fields:
                raise KeyError(f"Unsupported RunEvidenceManifest field: {key}")
            setattr(manifest, key, value)
        self.save_manifest(manifest)
        return manifest

    def write_json(
        self,
        relative_path: str | Path,
        payload: Any,
        *,
        plan_id: str | None = None,
        plan_version: str | None = None,
        source: str,
    ) -> str:
        """Write a run-bound JSON envelope and return its run-relative path."""

        relative = self._safe_relative(relative_path)
        target = self.run_dir / relative
        evidence_header = {
            "run_id": self.run_id,
            "plan_id": plan_id,
            "plan_version": plan_version or plan_version_for(plan_id),
            "source": source,
            "created_at": utc_now_str(),
        }
        serialized = to_jsonable(payload)
        document = (
            {**serialized, **evidence_header}
            if isinstance(serialized, dict)
            else {**evidence_header, "data": serialized}
        )
        self._write_json_file(target, document)
        return relative.as_posix()

    def write_markdown(
        self,
        relative_path: str | Path,
        content: str,
        *,
        plan_id: str | None,
        plan_version: str | None = None,
        source: str,
    ) -> str:
        """Write markdown with an explicit run/plan evidence header."""

        relative = self._safe_relative(relative_path)
        target = self.run_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        header = (
            "<!-- H-MARS run evidence\n"
            f"run_id: {self.run_id}\n"
            f"plan_id: {plan_id or 'none'}\n"
            f"plan_version: {plan_version or plan_version_for(plan_id)}\n"
            f"source: {source}\n"
            "-->\n\n"
        )
        target.write_text(header + str(content), encoding="utf-8")
        return relative.as_posix()

    def read_artifact(self, relative_path: str | Path) -> tuple[str, Any]:
        """Read only an artifact located below this run directory."""

        relative = self._safe_relative(relative_path)
        target = (self.run_dir / relative).resolve()
        run_root = self.run_dir.resolve()
        if target != run_root and run_root not in target.parents:
            raise ValueError("Artifact path escapes the selected run.")
        if not target.is_file():
            raise FileNotFoundError(f"Current run artifact is missing: {relative.as_posix()}")
        if target.suffix.lower() == ".json":
            with target.open("r", encoding="utf-8") as file:
                return "json", json.load(file)
        return "text", target.read_text(encoding="utf-8")

    @staticmethod
    def _safe_relative(path: str | Path) -> Path:
        relative = Path(path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Run artifact paths must be safe relative paths.")
        return relative

    @staticmethod
    def _write_json_file(target: Path, payload: Any) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(
            f".{target.name}.{os.getpid()}.{uuid4().hex}.tmp"
        )
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as file:
                json.dump(to_jsonable(payload), file, ensure_ascii=False, indent=2)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, target)
        finally:
            if temporary.exists():
                temporary.unlink()


class FinalAcceptanceResolver:
    """Resolve final status from planning and execution evidence only."""

    def resolve(
        self,
        *,
        run_id: str,
        planning_plan_id: str | None,
        executed_plan_id: str | None,
        planning_gate: dict[str, Any] | None,
        simulation_quality: dict[str, Any] | None,
        runtime_conflicts: dict[str, Any] | None,
        task_metrics: dict[str, Any] | None,
        deadline_metrics: dict[str, Any] | None,
        energy_metrics: dict[str, Any] | None,
        initial_judge_risks: list[Any] | None = None,
        manual_review_requirements: list[str] | None = None,
    ) -> dict[str, Any]:
        """Return an auditable final acceptance contract without changing a plan."""

        planning_gate = dict(planning_gate or {})
        simulation_quality = dict(simulation_quality or {})
        runtime_conflicts = dict(runtime_conflicts or {})
        task_metrics = dict(task_metrics or {})
        deadline_metrics = dict(deadline_metrics or {})
        energy_metrics = dict(energy_metrics or {})
        manual_requirements = _dedupe_strings(manual_review_requirements or [])
        planning_level = str(planning_gate.get("quality_level") or "unknown")
        execution = self._execution_quality(
            simulation_quality,
            runtime_conflicts,
            task_metrics,
            deadline_metrics,
            energy_metrics,
        )
        # Judge risks are bound to the pre-optimization candidate.  They remain
        # historical evidence, but are never copied verbatim into final risk
        # output.  Any risk still present is reconstructed below from the final
        # planning gate and execution artifacts, preventing stale quantities
        # such as "1 unassigned task" or "6 low-battery robots" from leaking.
        final_risk_categories = _final_risk_categories(
            planning_gate,
            execution,
            runtime_conflicts,
            task_metrics,
            deadline_metrics,
            energy_metrics,
        )
        for requirement in manual_requirements:
            final_risk_categories.update(_risk_categories(requirement))
        resolved_risks: list[str] = []
        revalidated_unresolved_risks: list[str] = []
        unclassified_initial_risks: list[str] = []
        for risk in _dedupe_strings(initial_judge_risks or []):
            categories = _risk_categories(risk)
            if not categories:
                revalidated_unresolved_risks.append(risk)
                unclassified_initial_risks.append(risk)
            elif categories & final_risk_categories:
                revalidated_unresolved_risks.append(risk)
            else:
                resolved_risks.append(risk)

        remaining_risks = _dedupe_strings(
            list(planning_gate.get("hard_violations", []) or [])
            + list(planning_gate.get("soft_risks", []) or [])
            + list(execution.get("reasons", []) or [])
            + manual_requirements
        )
        planning_rejected = planning_level == "rejected" or bool(planning_gate.get("hard_violations"))
        execution_rejected = execution["quality_level"] == "rejected"
        planning_accepted = bool(
            planning_gate.get(
                "accepted",
                planning_level in {"acceptable", "good", "excellent"},
            )
        )
        deterministic_review_reasons: list[str] = []
        if not planning_accepted and not planning_rejected:
            deterministic_review_reasons.append(
                f"planning_quality_not_accepted:{planning_level}"
            )
        if not execution.get("accepted") and not execution_rejected:
            deterministic_review_reasons.append(
                f"execution_quality_not_accepted:{execution.get('quality_level')}"
            )
        if unclassified_initial_risks:
            deterministic_review_reasons.append(
                "initial_judge_risk_not_classified_for_revalidation:"
                f"{len(unclassified_initial_risks)}"
            )
        remaining_risks = _dedupe_strings(
            remaining_risks + deterministic_review_reasons
        )
        if planning_rejected or execution_rejected:
            final_status = "rejected"
        elif manual_requirements or deterministic_review_reasons:
            final_status = "manual_review"
        elif remaining_risks:
            final_status = "approved_with_warnings"
        else:
            final_status = "approved"
        manual_review_required = final_status == "manual_review"
        manual_review_reasons = _dedupe_strings(
            manual_requirements + deterministic_review_reasons
        )

        return {
            "run_id": run_id,
            "planning_plan_id": planning_plan_id,
            "executed_plan_id": executed_plan_id,
            "planning_quality": planning_level,
            "execution_quality": execution["quality_level"],
            "final_status": final_status,
            "manual_review_required": manual_review_required,
            "manual_review_reasons": manual_review_reasons,
            "resolved_planning_risks": resolved_risks,
            "revalidated_unresolved_initial_risks": revalidated_unresolved_risks,
            "remaining_risks": remaining_risks,
            "execution_quality_detail": execution,
            "evidence": [
                _evidence("planning", "plan_quality_gate.quality_level", "not_equal", "rejected", planning_level),
                _evidence(
                    "simulation",
                    "task_metrics.completion_rate",
                    "greater_or_equal",
                    0.90,
                    _float(task_metrics.get("completion_rate"), simulation_quality.get("actual_completion", 0.0)),
                ),
                _evidence(
                    "simulation",
                    "runtime_conflict_report.runtime_collision_events",
                    "equal",
                    0,
                    int(runtime_conflicts.get("runtime_collision_events", 0) or 0),
                ),
                _evidence(
                    "simulation",
                    "runtime_conflict_report.edge_swap_events",
                    "equal",
                    0,
                    int(runtime_conflicts.get("edge_swap_events", 0) or 0),
                ),
                _evidence(
                    "simulation",
                    (
                        "runtime_conflict_report."
                        "runtime_narrow_aisle_capacity_events"
                    ),
                    "equal",
                    0,
                    int(
                        runtime_conflicts.get(
                            "runtime_narrow_aisle_capacity_events",
                            0,
                        )
                        or 0
                    ),
                ),
                _evidence(
                    "simulation",
                    "energy_metrics.energy_failure_count",
                    "equal",
                    0,
                    int(energy_metrics.get("energy_failure_count", 0) or 0),
                ),
            ],
            "resolved_at": utc_now_str(),
        }

    @staticmethod
    def _execution_quality(
        simulation_quality: dict[str, Any],
        runtime_conflicts: dict[str, Any],
        task_metrics: dict[str, Any],
        deadline_metrics: dict[str, Any],
        energy_metrics: dict[str, Any],
    ) -> dict[str, Any]:
        completion = _float(
            task_metrics.get("completion_rate"),
            simulation_quality.get("actual_completion", 0.0),
        )
        failed = int(task_metrics.get("failed_tasks", 0) or 0)
        unassigned = int(task_metrics.get("unassigned_tasks", 0) or 0)
        collisions = int(runtime_conflicts.get("runtime_collision_events", 0) or 0)
        edge_swaps = int(runtime_conflicts.get("edge_swap_events", 0) or 0)
        narrow_aisle_events = int(
            runtime_conflicts.get(
                "runtime_narrow_aisle_capacity_events",
                0,
            )
            or 0
        )
        energy_failures = int(energy_metrics.get("energy_failure_count", 0) or 0)
        late_tasks = int(deadline_metrics.get("late_task_count", 0) or 0)
        unserved_charging = int(energy_metrics.get("unserved_charging_request_count", 0) or 0)
        proximity = int(runtime_conflicts.get("proximity_warnings", 0) or 0)
        waits = int(runtime_conflicts.get("shared_resource_waits", 0) or 0)
        warning_battery_robots = int(
            energy_metrics.get("robots_below_warning_threshold", 0) or 0
        )
        critical_battery_robots = int(
            energy_metrics.get("robots_below_critical_threshold", 0) or 0
        )
        reasons: list[str] = []
        critical = []
        if completion < 0.90:
            critical.append(f"completion_rate_below_0.90:{completion:.4f}")
        if failed:
            critical.append(f"failed_tasks:{failed}")
        if unassigned:
            critical.append(f"unassigned_tasks:{unassigned}")
        if collisions:
            critical.append(f"runtime_collision_events:{collisions}")
        if edge_swaps:
            critical.append(f"edge_swap_events:{edge_swaps}")
        if narrow_aisle_events:
            critical.append(
                "runtime_narrow_aisle_capacity_events:"
                f"{narrow_aisle_events}"
            )
        if energy_failures:
            critical.append(f"energy_failure_count:{energy_failures}")
        reasons.extend(critical)
        if 0.90 <= completion < 1.0:
            reasons.append(f"partial_completion_rate:{completion:.4f}")
        if late_tasks:
            reasons.append(f"late_task_count:{late_tasks}")
        if unserved_charging:
            reasons.append(f"unserved_charging_request_count:{unserved_charging}")
        if proximity:
            reasons.append(f"proximity_warnings:{proximity}")
        if waits:
            reasons.append(f"shared_resource_waits:{waits}")
        if warning_battery_robots:
            reasons.append(
                f"energy_warning_robots_below_threshold:{warning_battery_robots}"
            )
        if critical_battery_robots:
            reasons.append(
                f"energy_critical_robots_below_threshold:{critical_battery_robots}"
            )
        if critical:
            level = "rejected"
        elif completion < 1.0:
            level = "acceptable"
        elif late_tasks or unserved_charging:
            level = "acceptable"
        elif proximity or waits or warning_battery_robots:
            level = "good"
        else:
            level = "excellent"
        return {
            "quality_level": level,
            "accepted": level not in {"poor", "rejected"},
            "reasons": reasons,
            "observed_metrics": {
                "completion_rate": completion,
                "failed_tasks": failed,
                "unassigned_tasks": unassigned,
                "runtime_collision_events": collisions,
                "edge_swap_events": edge_swaps,
                "runtime_narrow_aisle_capacity_events": narrow_aisle_events,
                "energy_failure_count": energy_failures,
                "late_task_count": late_tasks,
                "unserved_charging_request_count": unserved_charging,
                "proximity_warnings": proximity,
                "shared_resource_waits": waits,
                "robots_below_warning_threshold": warning_battery_robots,
                "robots_below_critical_threshold": critical_battery_robots,
            },
            "thresholds": {
                "minimum_completion_rate": 0.90,
                "runtime_collision_events": 0,
                "edge_swap_events": 0,
                "runtime_narrow_aisle_capacity_events": 0,
                "energy_failure_count": 0,
            },
        }


def build_final_report(
    *,
    manifest: RunEvidenceManifest,
    scheduling: dict[str, Any],
    simulation: dict[str, Any],
    final_acceptance: dict[str, Any],
    runtime_conflicts: dict[str, Any],
) -> str:
    """Build the post-simulation final report from final, run-bound evidence."""

    judge = (
        scheduling.get("primary_judge_decision")
        if isinstance(scheduling.get("primary_judge_decision"), dict)
        else scheduling.get("judge_decision", {})
        if isinstance(scheduling.get("judge_decision"), dict)
        else {}
    )
    debate = (
        scheduling.get("primary_a2a_debate")
        if isinstance(scheduling.get("primary_a2a_debate"), dict)
        else scheduling.get("a2a_debate", {})
        if isinstance(scheduling.get("a2a_debate"), dict)
        else {}
    )
    optimization = (
        scheduling.get("optimization_trace", {})
        if isinstance(scheduling.get("optimization_trace"), dict)
        else {}
    )
    quality = simulation.get("quality_report", {}) if isinstance(simulation.get("quality_report"), dict) else {}
    task_metrics = simulation.get("task_metrics", {}) if isinstance(simulation.get("task_metrics"), dict) else {}
    deadline_metrics = (
        simulation.get("deadline_metrics", {})
        if isinstance(simulation.get("deadline_metrics"), dict)
        else {}
    )
    energy_metrics = simulation.get("energy_metrics", {}) if isinstance(simulation.get("energy_metrics"), dict) else {}
    directives = _accepted_directives(optimization)
    replans = simulation.get("replan_plan_ids", [])
    remaining = final_acceptance.get("remaining_risks", [])
    resolved = final_acceptance.get("resolved_planning_risks", [])
    unresolved_initial = final_acceptance.get(
        "revalidated_unresolved_initial_risks",
        [],
    )

    return "\n".join(
        [
            "# H-MARS 最终运行证据报告",
            "",
            f"- run_id: `{manifest.run_id}`",
            f"- 初始最佳方案: `{manifest.initial_best_plan_id}`",
            f"- Judge 选择候选: `{manifest.judge_selected_candidate_id}`",
            f"- 采纳的优化方案: `{manifest.adopted_optimized_plan_id}`",
            f"- 最终执行方案: `{manifest.simulation_final_plan_id}`",
            "",
            "## 1. 初始候选与 Judge 裁决",
            "",
            f"- 初始候选: {', '.join(manifest.initial_candidate_plan_ids) or '无'}",
            f"- Judge 决策: {judge.get('decision', 'unknown')}",
            f"- Judge 有效选择依据: {judge.get('effective_selection_reason') or judge.get('selection_reason') or judge.get('reason', '无')}",
            f"- Judge 模型原始理由: {judge.get('reason', '无')}",
            f"- 规划周期数: {len(manifest.planning_cycles) or 1}",
            "",
            "## 2. 多智能体 Debate",
            "",
            f"- 状态: {debate.get('status', 'unknown')}",
            f"- 轮次: {debate.get('round_count', 0)}",
            f"- 消息数: {len(debate.get('messages', []) or [])}",
            f"- 冲突数: {debate.get('conflict_count', 0)}",
            "",
            "## 3. 采纳的 OptimizationDirective",
            "",
            _bullet_json(directives),
            "",
            "## 4. 优化后计划",
            "",
            f"- plan_id: `{manifest.adopted_optimized_plan_id}`",
            f"- 优化轮次: {optimization.get('completed_optimization_rounds', 0)}",
            f"- 得分提升: {optimization.get('score_improvement', 0)}",
            f"- 停止原因: {optimization.get('stopped_reason', 'unknown')}",
            "",
            "## 5. 仿真执行结果",
            "",
            f"- 完成任务: {task_metrics.get('completed_tasks', simulation.get('completed_task_count', 0))}",
            f"- 失败任务: {task_metrics.get('failed_tasks', simulation.get('failed_task_count', 0))}",
            f"- 完成率: {task_metrics.get('completion_rate', quality.get('actual_completion', 0))}",
            f"- 真实顶点碰撞事件: {runtime_conflicts.get('runtime_collision_events', 0)}",
            f"- 边交换事件: {runtime_conflicts.get('edge_swap_events', 0)}",
            f"- 共享资源等待: {runtime_conflicts.get('shared_resource_waits', 0)}",
            "",
            "## 6. 运行时重规划",
            "",
            f"- 重规划计划: {', '.join(replans) if replans else '无'}",
            f"- 重规划成功率: {quality.get('replan_success', 1.0)}",
            "",
            "## 7. 规划质量",
            "",
            f"- plan_id: `{final_acceptance.get('planning_plan_id')}`",
            f"- 质量级别: {final_acceptance.get('planning_quality', 'unknown')}",
            "",
            "## 8. 执行质量",
            "",
            f"- plan_id: `{final_acceptance.get('executed_plan_id')}`",
            f"- 质量级别: {final_acceptance.get('execution_quality', 'unknown')}",
            f"- Deadline 满足率: {deadline_metrics.get('deadline_satisfaction_normalized', 'unknown')}",
            f"- 最低电量: {energy_metrics.get('minimum_battery', 'unknown')}",
            f"- 能源执行失败: {energy_metrics.get('energy_failure_count', 0)}",
            "",
            "## 9. 最终 Acceptance",
            "",
            f"- 最终状态: {final_acceptance.get('final_status', 'unknown')}",
            f"- 是否需要人工复核: {final_acceptance.get('manual_review_required', False)}",
            f"- 已解决的初始风险: {', '.join(resolved) if resolved else '无'}",
            f"- 复核后仍属同类的初始风险: {', '.join(unresolved_initial) if unresolved_initial else '无'}",
            "",
            "## 10. 剩余风险",
            "",
            "\n".join(f"- {item}" for item in remaining) if remaining else "- 无",
            "",
            "## 证据绑定",
            "",
            f"- Planning Quality: `{manifest.planning_quality_artifact}`",
            f"- Simulation Quality: `{manifest.simulation_quality_artifact}`",
            f"- Runtime Conflict: `{manifest.runtime_conflict_artifact}`",
            f"- Final Acceptance: `{manifest.final_acceptance_artifact}`",
        ]
    )


def hash_dataset(data_dir: str | Path) -> str:
    """Hash all files in a dataset directory using stable relative ordering."""

    root = Path(data_dir)
    digest = hashlib.sha256()
    if not root.exists():
        digest.update(f"missing:{root.as_posix()}".encode("utf-8"))
        return digest.hexdigest()
    files = sorted(path for path in root.rglob("*") if path.is_file())
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        with path.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def hash_payload(payload: Any) -> str:
    """Return a deterministic SHA-256 for configuration evidence."""

    serialized = json.dumps(to_jsonable(payload), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def plan_version_for(plan_id: str | None) -> str | None:
    """Derive a readable immutable version label from an existing plan id."""

    if not plan_id:
        return None
    plan_id = str(plan_id)
    if "_local_replan_" in plan_id:
        return "runtime_replan"
    if "__opt_r" in plan_id:
        suffix = plan_id.split("__opt_r", 1)[1].split("_", 1)[0]
        return f"optimization_round_{suffix}"
    return "candidate_v0"


def _float(value: Any, fallback: Any = 0.0) -> float:
    try:
        return float(fallback if value is None else value)
    except (TypeError, ValueError):
        return 0.0


def _dedupe_strings(values: list[Any]) -> list[str]:
    result: list[str] = []
    for value in values:
        text = str(value).strip()
        if text and text not in result:
            result.append(text)
    return result


def _risk_category(risk: str) -> str | None:
    """Return one stable primary category for legacy callers."""

    categories = _risk_categories(risk)
    for category in ("deadline", "energy", "traffic", "rule", "task"):
        if category in categories:
            return category
    return None


def _risk_categories(risk: str) -> set[str]:
    """Classify a risk without confusing fields such as ``late_task_count``."""

    text = str(risk).lower()
    categories: set[str] = set()
    token_groups = {
        "deadline": ("deadline", "late", "lateness", "超期", "延迟", "截止"),
        "energy": ("energy", "battery", "charging", "电量", "充电", "能源"),
        "traffic": (
            "traffic",
            "collision",
            "edge_swap",
            "congestion",
            "proximity",
            "shared_resource",
            "交通",
            "碰撞",
            "拥堵",
        ),
    }
    for category, tokens in token_groups.items():
        if any(token in text for token in tokens):
            categories.add(category)
    task_specific_tokens = (
        "unassigned",
        "completion",
        "failed_task",
        "failed task",
        "未分配",
        "完成率",
        "任务失败",
    )
    if any(token in text for token in task_specific_tokens) or (
        "deadline" not in categories
        and any(token in text for token in ("task", "任务"))
    ):
        categories.add("task")
    explicit_rule_tokens = (
        "rule",
        "violation",
        "replan",
        "规则",
        "违规",
        "重规划",
    )
    generic_constraint_tokens = ("constraint", "约束")
    if any(token in text for token in explicit_rule_tokens) or (
        "task" not in categories
        and any(token in text for token in generic_constraint_tokens)
    ):
        categories.add("rule")
    return categories


def _final_risk_categories(
    planning_gate: dict[str, Any],
    execution: dict[str, Any],
    runtime_conflicts: dict[str, Any],
    task_metrics: dict[str, Any],
    deadline_metrics: dict[str, Any],
    energy_metrics: dict[str, Any],
) -> set[str]:
    categories: set[str] = set()
    for risk in list(planning_gate.get("hard_violations", []) or []) + list(
        planning_gate.get("soft_risks", []) or []
    ):
        categories.update(_risk_categories(str(risk)))
    if (
        _float(task_metrics.get("completion_rate"), 0) < 1
        or int(task_metrics.get("failed_tasks", 0) or 0)
        or int(task_metrics.get("unassigned_tasks", 0) or 0)
    ):
        categories.add("task")
    if (
        int(runtime_conflicts.get("runtime_collision_events", 0) or 0)
        or int(runtime_conflicts.get("edge_swap_events", 0) or 0)
        or int(
            runtime_conflicts.get(
                "runtime_narrow_aisle_capacity_events",
                0,
            )
            or 0
        )
    ):
        categories.add("traffic")
    if int(energy_metrics.get("energy_failure_count", 0) or 0) or int(
        energy_metrics.get("unserved_charging_request_count", 0) or 0
    ):
        categories.add("energy")
    if int(deadline_metrics.get("late_task_count", 0) or 0):
        categories.add("deadline")
    for reason in execution.get("reasons", []):
        categories.update(_risk_categories(str(reason)))
    return categories


def _evidence(
    artifact: str,
    field: str,
    operator: str,
    threshold: Any,
    observed: Any,
) -> dict[str, Any]:
    return {
        "artifact": artifact,
        "field": field,
        "operator": operator,
        "threshold": threshold,
        "observed": observed,
    }


def _bullet_json(values: Any) -> str:
    if not isinstance(values, list) or not values:
        return "- 无"
    return "\n".join(
        f"- `{json.dumps(to_jsonable(item), ensure_ascii=False, sort_keys=True)}`"
        for item in values
    )


def _accepted_directives(optimization_trace: dict[str, Any]) -> list[dict[str, Any]]:
    """Return only validator-accepted directives from rounds actually adopted."""

    accepted: list[dict[str, Any]] = []
    for round_item in optimization_trace.get("rounds", []) or []:
        if not isinstance(round_item, dict) or not round_item.get("adopted"):
            continue
        for directive in round_item.get("accepted_parameter_directives", []) or []:
            if isinstance(directive, dict):
                accepted.append(directive)
    return accepted
