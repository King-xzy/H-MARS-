"""Dependency-aware recomputation scopes for OptimizationLoop rounds."""

from __future__ import annotations

from enum import Enum
from typing import Any


class OptimizationScope(str, Enum):
    """Earliest scheduling stage invalidated by an accepted parameter patch."""

    MRTA = "MRTA"
    MAPF = "MAPF"
    TRAFFIC = "TRAFFIC"
    CHARGING = "CHARGING"
    RULE_RAG = "RULE_RAG"
    SCORING = "SCORING"

    @property
    def stages(self) -> tuple[str, ...]:
        """Return the dependency-safe stages that must be recomputed."""

        order = ("MRTA", "MAPF", "TRAFFIC", "CHARGING", "RULE_RAG", "SCORING")
        return order[order.index(self.value) :]

    @classmethod
    def from_profile(cls, profile: dict[str, Any]) -> "OptimizationScope":
        """Find the earliest target among whitelist-accepted directives."""

        priority = {
            "mrta": cls.MRTA,
            "mapf": cls.MAPF,
            "traffic": cls.TRAFFIC,
            "charging": cls.CHARGING,
            "rule_rag": cls.RULE_RAG,
            "game_scoring": cls.SCORING,
        }
        scopes = []
        for item in profile.get("accepted_parameter_directives", []):
            if not isinstance(item, dict):
                continue
            target = str(item.get("target") or str(item.get("canonical_parameter", "")).split(".", 1)[0])
            if target in priority:
                scopes.append(priority[target])
        structural_actions = [
            item
            for item in profile.get("structural_actions", [])
            if isinstance(item, dict)
        ]
        if any(
            str(item.get("action_type")) == "SET_MAPF_PRIORITY"
            for item in structural_actions
        ):
            scopes.append(cls.MAPF)
        if any(
            str(item.get("action_type"))
            in {"REASSIGN_TASK", "SWAP_TASK_ORDER", "INSERT_CHARGE"}
            for item in structural_actions
        ):
            scopes.append(cls.MRTA)
        if int(profile.get("max_tasks_per_robot", 1) or 1) != 1:
            scopes.append(cls.MRTA)
        if float(profile.get("low_battery_threshold", 30.0) or 30.0) != 30.0:
            scopes.append(cls.MRTA)
        if float(profile.get("local_load_penalty", 0.01) or 0.01) != 0.01:
            scopes.append(cls.MRTA)
        if bool(profile.get("enforce_global_task_capacity", False)):
            scopes.append(cls.MRTA)
        if int(profile.get("mapf_max_time", 200) or 200) != 200:
            scopes.append(cls.MAPF)
        traffic = profile.get("traffic_parameters", {})
        if isinstance(traffic, dict) and (
            int(traffic.get("critical_conflict_threshold", 3) or 3) != 3
            or float(traffic.get("manual_review_severity_threshold", 5.0) or 5.0) != 5.0
        ):
            scopes.append(cls.TRAFFIC)
        charging = profile.get("charging_parameters", {})
        if isinstance(charging, dict) and (
            float(charging.get("low_battery_threshold", 30.0) or 30.0) != 30.0
            or float(charging.get("safe_battery_threshold", 45.0) or 45.0) != 45.0
            or float(charging.get("reserve_battery", 10.0) or 10.0) != 10.0
        ):
            scopes.append(cls.CHARGING)
        if not scopes:
            return cls.SCORING
        order = list(cls)
        return min(scopes, key=order.index)
