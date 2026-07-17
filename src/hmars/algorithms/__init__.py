"""Scheduling, allocation, path planning, and optimization algorithms."""

from hmars.algorithms.allocation_scoring import AllocationScoreResult, score_robot_task_assignment
from hmars.algorithms.auction_allocator import AuctionAllocator, RobotBid
from hmars.algorithms.battery_model import BatteryConsumptionResult, BatteryModel
from hmars.algorithms.cbs_planner import CBSPlanner
from hmars.algorithms.charging_scheduler import ChargingDecision, ChargingScheduler
from hmars.algorithms.charging_service import (
    ChargingAnalysisConfig,
    ChargingService,
    save_charging_analysis_result,
)
from hmars.algorithms.conflict_detector import ConflictDetector
from hmars.algorithms.congestion_pricing import CongestionPricing
from hmars.algorithms.deadlock_detector import DeadlockDetector
from hmars.algorithms.energy_risk import EnergyRiskAnalyzer, EnergyRiskSummary
from hmars.algorithms.game_scoring import GameScoreBreakdown, GameScoring, GameScoringConfig
from hmars.algorithms.game_scoring_service import (
    GameScoringService,
    GameScoringServiceConfig,
    save_game_scoring_result,
)
from hmars.algorithms.mapf_prioritized import PrioritizedMAPFPlanner
from hmars.algorithms.ortools_allocator import ORToolsAllocator
from hmars.algorithms.opportunity_charging import OpportunityChargingAdvisor
from hmars.algorithms.path_planner import AStarPathPlanner
from hmars.algorithms.path_planning_service import (
    PathPlanningConfig,
    PathPlanningService,
    save_path_planning_result,
)
from hmars.algorithms.pareto_analysis import ParetoAnalyzer
from hmars.algorithms.plan_comparator import PlanComparator, PlanComparisonResult
from hmars.algorithms.reservation_table import ReservationTable
from hmars.algorithms.rhcr_planner import RHCRPlanner
from hmars.algorithms.right_of_way import RightOfWayDecision, RightOfWayManager
from hmars.algorithms.task_allocator import (
    TaskAllocationConfig,
    TaskAllocator,
    save_allocation_result,
)
from hmars.algorithms.traffic_manager import TrafficControlAction, TrafficManager
from hmars.algorithms.traffic_service import (
    TrafficAnalysisConfig,
    TrafficService,
    save_traffic_analysis_result,
)
from hmars.algorithms.time_expanded_astar import TimeExpandedAStarPlanner

__all__ = [
    "AllocationScoreResult",
    "AStarPathPlanner",
    "AuctionAllocator",
    "BatteryConsumptionResult",
    "BatteryModel",
    "CBSPlanner",
    "ChargingAnalysisConfig",
    "ChargingDecision",
    "ChargingScheduler",
    "ChargingService",
    "ConflictDetector",
    "CongestionPricing",
    "DeadlockDetector",
    "EnergyRiskAnalyzer",
    "EnergyRiskSummary",
    "GameScoreBreakdown",
    "GameScoring",
    "GameScoringConfig",
    "GameScoringService",
    "GameScoringServiceConfig",
    "ORToolsAllocator",
    "OpportunityChargingAdvisor",
    "PathPlanningConfig",
    "PathPlanningService",
    "ParetoAnalyzer",
    "PlanComparator",
    "PlanComparisonResult",
    "PrioritizedMAPFPlanner",
    "ReservationTable",
    "RHCRPlanner",
    "RightOfWayDecision",
    "RightOfWayManager",
    "RobotBid",
    "TaskAllocationConfig",
    "TaskAllocator",
    "TrafficAnalysisConfig",
    "TrafficControlAction",
    "TrafficManager",
    "TrafficService",
    "TimeExpandedAStarPlanner",
    "save_allocation_result",
    "save_charging_analysis_result",
    "save_game_scoring_result",
    "save_path_planning_result",
    "save_traffic_analysis_result",
    "score_robot_task_assignment",
]
