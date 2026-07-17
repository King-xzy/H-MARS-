"""Core enumerations used across H-MARS data, algorithms, and agents."""

from enum import Enum


class RobotStatus(str, Enum):
    """Operational status for AMR/AGV robots."""

    IDLE = "idle"
    BUSY = "busy"
    CHARGING = "charging"
    FAULT = "fault"
    OFFLINE = "offline"


class OrderStatus(str, Enum):
    """Lifecycle status for warehouse orders."""

    PENDING = "pending"
    ASSIGNED = "assigned"
    PICKING = "picking"
    DELIVERING = "delivering"
    COMPLETED = "completed"
    DELAYED = "delayed"
    CANCELLED = "cancelled"


class TaskStatus(str, Enum):
    """Lifecycle status for executable robot tasks."""

    CREATED = "created"
    ASSIGNED = "assigned"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    REPLANNED = "replanned"


class ChargerStatus(str, Enum):
    """Status for charging piles or charging zones."""

    AVAILABLE = "available"
    OCCUPIED = "occupied"
    FAULT = "fault"


class OrderType(str, Enum):
    """Order business type used by prioritization and constraints."""

    NORMAL = "normal"
    URGENT = "urgent"
    FRAGILE = "fragile"
    HEAVY = "heavy"


class AgentRole(str, Enum):
    """Fixed agent roles in the H-MARS hybrid multi-agent layer."""

    DISPATCHER = "dispatcher"
    ORDER_PRIORITY = "order_priority"
    ROBOT_RESOURCE = "robot_resource"
    TRAFFIC_SAFETY = "traffic_safety"
    CHARGING_RESOURCE = "charging_resource"
    RULE_RAG = "rule_rag"
    JUDGE = "judge"
    REPORT = "report"


class MessageType(str, Enum):
    """Structured A2A message categories reserved for later modules."""

    REQUEST = "request"
    RESPONSE = "response"
    PROPOSAL = "proposal"
    SUPPORT = "support"
    OBJECTION = "objection"
    EVIDENCE = "evidence"
    SUGGESTION = "suggestion"
    DECISION = "decision"
    REPORT = "report"


class PlanStrategy(str, Enum):
    """High-level candidate plan strategies for scheduling evaluation."""

    TIME_FIRST = "time_first"
    DISTANCE_FIRST = "distance_first"
    SAFETY_FIRST = "safety_first"
    ENERGY_FIRST = "energy_first"
    GAME_BALANCED = "game_balanced"


class EventType(str, Enum):
    """Simulation and replanning event types."""

    ROBOT_FAULT = "robot_fault"
    AISLE_BLOCKED = "aisle_blocked"
    URGENT_ORDER_INSERTED = "urgent_order_inserted"
    CHARGER_OCCUPIED = "charger_occupied"
    BATTERY_DROP = "battery_drop"
