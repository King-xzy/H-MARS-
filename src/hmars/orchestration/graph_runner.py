"""Unified runner for the H-MARS LangGraph multi-agent workflow."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable

from hmars.a2a import A2AMessageBus, save_a2a_messages, save_a2a_opinions
from hmars.agents import (
    ChargingResourceAgent,
    DispatcherAgent,
    JudgeAgent,
    OrderPriorityAgent,
    ReportAgent,
    RobotResourceAgent,
    RuleRAGAgent,
    TrafficSafetyAgent,
)
from hmars.llm import AgentLLMService, LLMClientFactory, LLMTraceLogger, PromptManager, load_llm_runtime_config
from hmars.mcp_tools.tool_chain import ToolChainRunner
from hmars.mcp_tools.tool_registry import create_default_registry
from hmars.orchestration.graph_state import create_initial_state
from hmars.orchestration.graph_trace import save_graph_trace
from hmars.orchestration.experiment_treatment import (
    ExperimentAblatedAgent,
    normalize_experiment_treatment,
)
from hmars.orchestration.langgraph_workflow import compile_hmars_graph
from hmars.orchestration.optimization_coordinator import OptimizationCoordinator
from hmars.rag.serialization import to_jsonable


class HMARSLangGraphRunner:
    """Run the H-MARS LangGraph multi-agent scheduling workflow."""

    def __init__(
        self,
        data_dir: str = "data/sample",
        user_goal: str = "Generate an optimized warehouse robot scheduling plan.",
        use_real_llm_if_available: bool = True,
        simulation_feedback: dict[str, Any] | None = None,
        llm_execution_mode: str = "full",
        llm_timeout_seconds: int | None = None,
        llm_max_retry: int | None = None,
        llm_fallback: bool = True,
        lifecycle_callback: Callable[[str, dict[str, Any] | None], None] | None = None,
        run_id: str | None = None,
        experiment_treatment: dict[str, Any] | str | None = None,
    ):
        """Create runner."""

        self.data_dir = data_dir
        self.user_goal = user_goal
        self.use_real_llm_if_available = use_real_llm_if_available
        self.simulation_feedback = simulation_feedback or {}
        self.llm_execution_mode = llm_execution_mode
        self.llm_timeout_seconds = llm_timeout_seconds
        self.llm_max_retry = llm_max_retry
        self.llm_fallback = llm_fallback
        self.lifecycle_callback = lifecycle_callback
        self.run_id = run_id
        self.experiment_treatment = experiment_treatment

    def run(self) -> dict[str, Any]:
        """Execute compiled LangGraph and save traces."""

        registry = create_default_registry(self.data_dir)
        message_bus = A2AMessageBus()
        client, provider_requested, provider_actual, mock_fallback, runtime = self._create_llm_client()
        self._print_llm_status(runtime, client.__class__.__name__)
        llm_service = AgentLLMService(
            client=client,
            prompt_manager=PromptManager.create_default(),
            trace_logger=LLMTraceLogger(),
            fallback_to_mock=runtime.fallback_to_mock,
            require_real_api=runtime.require_real_api,
            execution_mode=self.llm_execution_mode,
            max_retry=runtime.max_retry,
            token_budgets=runtime.agent_token_budgets,
        )
        tool_chain = ToolChainRunner(registry, lifecycle_callback=self.lifecycle_callback)
        treatment = normalize_experiment_treatment(self.experiment_treatment)
        agents = {
            "dispatcher": DispatcherAgent(llm_service, registry, tool_chain, message_bus),
            "order_priority": OrderPriorityAgent(llm_service, message_bus),
            "robot_resource": RobotResourceAgent(llm_service, message_bus),
            "traffic_safety": TrafficSafetyAgent(llm_service, message_bus),
            "charging_resource": ChargingResourceAgent(llm_service, message_bus),
            "rule_rag": RuleRAGAgent(llm_service, message_bus),
            "optimization": OptimizationCoordinator(
                llm_service,
                tool_chain,
                message_bus,
                self.lifecycle_callback,
                self.llm_execution_mode,
            ),
            "judge": JudgeAgent(llm_service, message_bus),
            "report": ReportAgent(llm_service, message_bus),
        }
        if treatment is not None and treatment.strict_role_ablation:
            enabled_roles = set(treatment.enabled_agent_roles)
            role_bindings = {
                "order_priority": ("OrderPriorityAgent", "order_priority"),
                "robot_resource": ("RobotResourceAgent", "robot_resource"),
                "traffic_safety": ("TrafficSafetyAgent", "traffic_safety"),
                "charging_resource": ("ChargingResourceAgent", "charging_resource"),
                "rule_rag": ("RuleRAGAgent", "rule_rag"),
                "judge": ("JudgeAgent", "judge"),
                "report": ("ReportAgent", "report"),
            }
            for key, (agent_name, role) in role_bindings.items():
                if role not in enabled_roles:
                    agents[key] = ExperimentAblatedAgent(agent_name, role)
        graph = compile_hmars_graph(agents)
        state = create_initial_state(self.data_dir, self.user_goal, run_id=self.run_id)
        state["simulation_feedback"] = self.simulation_feedback
        if treatment is not None:
            state["metadata"].update(
                {
                    "experiment_treatment": treatment.model_dump(mode="json"),
                    "strict_role_ablation": treatment.strict_role_ablation,
                    "configured_enabled_agent_roles": list(
                        treatment.enabled_agent_roles
                    ),
                    "configured_ablated_agent_roles": list(
                        treatment.ablated_agent_roles
                    ),
                }
            )
        run_id = str(state["run_id"])
        state["metadata"].update(
            {
                "run_id": run_id,
                "llm_provider_requested": provider_requested,
                "llm_provider_actual": provider_actual,
                "llm_model": client.model,
                "active_client_type": client.__class__.__name__,
                "mock_fallback": mock_fallback,
                "fallback_to_mock": runtime.fallback_to_mock,
                "require_real_api": runtime.require_real_api,
                "api_key_present": runtime.api_key_present,
                "llm_base_url": runtime.base_url,
                "tool_count": len(registry.list_tools()),
                "graph_node_count": 10,
                "judge_decision_source": "pending",
                "report_summary_source": "pending",
                "llm_execution_mode": self.llm_execution_mode,
                "llm_timeout_seconds": runtime.timeout,
                "llm_max_retry": runtime.max_retry,
                "llm_fallback": runtime.fallback_to_mock,
            }
        )
        final_state = graph.invoke(state)
        final_state["a2a_messages"] = to_jsonable(message_bus.get_messages())
        final_state["llm_traces"] = _bind_llm_trace_run_id(
            to_jsonable(llm_service.trace_logger.get_records()),
            run_id,
        )
        if treatment is not None:
            observed_llm_agents = sorted(
                {
                    str(item.get("metadata", {}).get("agent_name"))
                    for item in final_state["llm_traces"]
                    if isinstance(item, dict)
                    and isinstance(item.get("metadata"), dict)
                    and item["metadata"].get("agent_name")
                }
            )
            final_state["metadata"]["observed_llm_agent_names"] = observed_llm_agents
            final_state["metadata"]["observed_opinion_roles"] = sorted(
                {
                    str(item.get("role"))
                    for item in final_state.get("a2a_opinions", [])
                    if isinstance(item, dict) and item.get("role")
                }
            )
        agent_sources = self._complete_agent_sources(final_state)
        if mock_fallback:
            agent_sources = {
                agent: ("mock_fallback" if source in {"mock_local", "fast_local"} else source)
                for agent, source in agent_sources.items()
            }
        elif self.llm_execution_mode == "mock" or not self.use_real_llm_if_available:
            agent_sources = {
                agent: ("mock_local" if source == "mock_fallback" else source)
                for agent, source in agent_sources.items()
            }
        agent_llm_diagnostics = self._agent_llm_diagnostics(
            final_state["llm_traces"], agent_sources, self.llm_execution_mode, runtime
        )
        mock_fallback_agents = [agent for agent, source in agent_sources.items() if source == "mock_fallback"]
        real_api_failed_agents = [agent for agent, source in agent_sources.items() if str(source).endswith("_failed")]
        unknown_llm_agents = [agent for agent, source in agent_sources.items() if source in {"unknown", "not_called"}]
        all_agents_using_real_api = all(source == "real_api" for source in agent_sources.values())
        all_agents_using_mock = all(source in {"mock_fallback", "mock_local", "fast_local"} for source in agent_sources.values())
        all_agents_failed_real_api = all(source == "real_api_failed" for source in agent_sources.values())
        source_summary = self._source_summary(agent_sources)
        judge_source = self._analysis_source(final_state, "judge_llm_analysis")
        report_source = self._analysis_source(final_state, "report_llm_analysis")
        final_state["agent_llm_sources"] = agent_sources
        final_state["metadata"].update(
            {
                "agent_llm_sources": agent_sources,
                "agent_llm_diagnostics": agent_llm_diagnostics,
                "all_agents_using_real_api": all_agents_using_real_api,
                "all_agents_using_mock": all_agents_using_mock,
                "all_agents_failed_real_api": all_agents_failed_real_api,
                "mock_fallback_agents": mock_fallback_agents,
                "real_api_failed_agents": real_api_failed_agents,
                "unknown_llm_agents": unknown_llm_agents,
                "judge_decision_source": judge_source,
                "report_summary_source": report_source,
                "agent_llm_source_summary": source_summary,
                "agent_llm_source": source_summary,
                "llm_last_error": llm_service.last_error,
                "optimization_advisor_source": (final_state.get("llm_optimization_advice") or {}).get("advisor_source"),
                "real_agent_count": sum(source == "real_api" for source in agent_sources.values()),
                "local_agent_count": sum(source in {"mock_local", "fast_local", "mock_fallback"} for source in agent_sources.values()),
            }
        )
        graph_trace_path = save_graph_trace(final_state)
        a2a_messages_path = save_a2a_messages(message_bus.get_messages(), run_id=run_id)
        a2a_opinions_path = save_a2a_opinions(final_state.get("a2a_opinions", []), run_id=run_id)
        llm_trace_path = llm_service.trace_logger.save(run_id=run_id)
        final_state["metadata"].update(
            {
                "graph_trace_path": graph_trace_path,
                "a2a_messages_path": a2a_messages_path,
                "a2a_opinions_path": a2a_opinions_path,
                "llm_trace_path": llm_trace_path,
                "report_path": final_state.get("metadata", {}).get("report_path"),
            }
        )
        return to_jsonable(final_state)

    def _create_llm_client(self):
        runtime = load_llm_runtime_config()
        runtime = replace(
            runtime,
            timeout=self.llm_timeout_seconds or runtime.timeout,
            max_retry=runtime.max_retry if self.llm_max_retry is None else self.llm_max_retry,
            fallback_to_mock=self.llm_fallback,
            require_real_api=False if self.llm_fallback else runtime.require_real_api,
        )
        if not self.use_real_llm_if_available or self.llm_execution_mode == "mock":
            runtime = replace(runtime, use_llm=False, provider="mock", fallback_to_mock=True, require_real_api=False)
        requested = runtime.provider if runtime.use_llm else "mock"
        client = LLMClientFactory.create_from_runtime(runtime)
        if client.provider == "openai_compatible":
            return client, requested, "openai_compatible", False, runtime
        if requested == "openai_compatible":
            return client, requested, "mock_fallback", True, runtime
        return client, requested, "mock", False, runtime

    @staticmethod
    def _print_llm_status(runtime, active_client: str) -> None:
        print(f"[LLM] use_llm={runtime.use_llm}")
        print(f"[LLM] provider={runtime.provider}")
        print(f"[LLM] api_key_present={runtime.api_key_present}")
        print(f"[LLM] base_url={runtime.base_url}")
        print(f"[LLM] model={runtime.env_model}")
        print(f"[LLM] fallback_to_mock={runtime.fallback_to_mock}")
        print(f"[LLM] require_real_api={runtime.require_real_api}")
        print(f"[LLM] active_client={active_client}")

    @staticmethod
    def _complete_agent_sources(state: dict[str, Any]) -> dict[str, str]:
        agents = [
            "DispatcherAgent",
            "OrderPriorityAgent",
            "RobotResourceAgent",
            "TrafficSafetyAgent",
            "ChargingResourceAgent",
            "RuleRAGAgent",
            "JudgeAgent",
            "ReportAgent",
        ]
        analysis_fields = {
            "DispatcherAgent": "dispatcher_llm_analysis",
            "OrderPriorityAgent": "order_priority_llm_analysis",
            "RobotResourceAgent": "robot_resource_llm_analysis",
            "TrafficSafetyAgent": "traffic_safety_llm_analysis",
            "ChargingResourceAgent": "charging_resource_llm_analysis",
            "RuleRAGAgent": "rule_rag_llm_analysis",
            "JudgeAgent": "judge_llm_analysis",
            "ReportAgent": "report_llm_analysis",
        }
        sources = state.get("agent_llm_sources", {}) if isinstance(state.get("agent_llm_sources"), dict) else {}
        completed: dict[str, str] = {}
        for agent in agents:
            analysis = state.get(analysis_fields[agent], {})
            if isinstance(analysis, dict) and analysis.get("llm_source"):
                completed[agent] = str(analysis["llm_source"])
            elif sources.get(agent):
                completed[agent] = str(sources[agent])
            else:
                completed[agent] = "not_called"
        return completed

    @staticmethod
    def _analysis_source(state: dict[str, Any], field_name: str) -> str:
        analysis = state.get(field_name, {})
        if isinstance(analysis, dict) and analysis.get("llm_source"):
            return str(analysis["llm_source"])
        return "not_called"

    @staticmethod
    def _source_summary(agent_sources: dict[str, str]) -> str:
        values = set(agent_sources.values())
        if not values or values <= {"unknown", "not_called"}:
            return "unknown"
        if values == {"real_api"}:
            return "all_real_api"
        if values == {"mock_fallback"}:
            return "all_mock_fallback"
        if values == {"mock_local"}:
            return "all_mock_local"
        if values <= {"fast_local", "real_api"} and "fast_local" in values:
            return "fast_hybrid"
        if values == {"real_api_failed"}:
            return "all_real_api_failed"
        return "mixed"

    @staticmethod
    def _agent_llm_diagnostics(
        traces: list[dict[str, Any]], agent_sources: dict[str, str], execution_mode: str, runtime: Any,
    ) -> dict[str, dict[str, Any]]:
        """Aggregate request and fallback traces into frontend-safe agent diagnostics."""
        diagnostics: dict[str, dict[str, Any]] = {}
        subjects = dict(agent_sources)
        auxiliary_agents = {
            str((item.get("metadata") or {}).get("agent_name"))
            for item in traces
            if isinstance(item, dict)
            and isinstance(item.get("metadata"), dict)
            and (item.get("metadata") or {}).get("agent_name")
        }
        if "LLMOptimizationAdvisor" in auxiliary_agents:
            subjects["LLMOptimizationAdvisor"] = "unknown"
        for agent, source in subjects.items():
            records = [
                item for item in traces
                if isinstance(item, dict)
                and isinstance(item.get("metadata"), dict)
                and str(item["metadata"].get("agent_name", "")) == agent
            ]
            real_records = [item for item in records if item.get("provider") == "openai_compatible"]
            failed_real = [item for item in real_records if not item.get("success")]
            successful_real = [item for item in real_records if item.get("success")]
            if agent not in agent_sources:
                final_record = records[-1] if records else {}
                final_meta = final_record.get("metadata", {}) if isinstance(final_record.get("metadata"), dict) else {}
                if successful_real:
                    source = "real_api"
                elif final_record.get("provider") == "mock" and final_meta.get("fallback_from_provider"):
                    source = "mock_fallback"
                elif failed_real:
                    source = "real_api_failed"
                elif final_record.get("provider") == "mock":
                    source = "mock_local"
            last_failure = failed_real[-1] if failed_real else {}
            failure_meta = last_failure.get("metadata", {}) if isinstance(last_failure.get("metadata"), dict) else {}
            factory_fallback = source == "mock_fallback" and not real_records
            missing_vars = runtime.missing_real_api_vars() if factory_fallback and hasattr(runtime, "missing_real_api_vars") else []
            attempts = [
                int((item.get("metadata") or {}).get("attempt_count", 0) or 0)
                for item in records if isinstance(item.get("metadata"), dict)
            ]
            retries = [
                int((item.get("metadata") or {}).get("retry_count", 0) or 0)
                for item in records if isinstance(item.get("metadata"), dict)
            ]
            retry_reasons = []
            for item in real_records:
                reason = str((item.get("metadata") or {}).get("retry_reason") or "")
                if reason and reason not in retry_reasons:
                    retry_reasons.append(reason)
            finish_reasons = [
                (item.get("response_summary") or {}).get("finish_reason")
                or (item.get("metadata") or {}).get("finish_reason")
                for item in real_records
            ]
            usage_rows = [
                (item.get("response_summary") or {}).get("usage", {})
                for item in real_records
                if isinstance(item.get("response_summary"), dict)
            ]
            requested_model = next(
                (
                    (item.get("prompt_summary") or {}).get("requested_model")
                    or (item.get("metadata") or {}).get("requested_model")
                    or item.get("model")
                    for item in real_records
                ),
                getattr(runtime, "env_model", None),
            )
            successful_response = successful_real[-1] if successful_real else {}
            successful_meta = successful_response.get("metadata", {}) if isinstance(successful_response.get("metadata"), dict) else {}
            diagnostics[agent] = {
                "agent": agent,
                "execution_mode": execution_mode,
                "request_result": "real_recovered" if successful_real and failed_real else "real_success" if successful_real else "real_failed" if failed_real or factory_fallback else "local_not_requested",
                "failure_reason": last_failure.get("error") or (f"Real LLM configuration missing: {', '.join(missing_vars)}" if missing_vars else "Real LLM client initialization fell back to Mock" if factory_fallback else None),
                "failure_category": failure_meta.get("error_category") or failure_meta.get("error_type") or ("configuration_missing" if factory_fallback else None),
                "http_status_code": failure_meta.get("http_status_code"),
                "timeout_seconds": failure_meta.get("timeout_seconds", getattr(runtime, "timeout", None)),
                "attempt_count": max(attempts, default=0),
                "retry_count": max(retries, default=0),
                "fallback_used": source == "mock_fallback",
                "final_result_source": source,
                "provider": records[-1].get("provider") if records else getattr(runtime, "provider", None),
                "model": records[-1].get("model") if records else getattr(runtime, "env_model", None),
                "requested_model": requested_model,
                "response_model": successful_meta.get("response_model") or successful_response.get("model"),
                "final_model": records[-1].get("model") if records else requested_model,
                "finish_reason": next((value for value in reversed(finish_reasons) if value), None),
                "token_used": sum(int(item.get("total_tokens", 0) or 0) for item in usage_rows),
                "prompt_tokens": sum(int(item.get("prompt_tokens", 0) or 0) for item in usage_rows),
                "completion_tokens": sum(int(item.get("completion_tokens", 0) or 0) for item in usage_rows),
                "retry_reason": ",".join(retry_reasons) or None,
                "request_max_tokens": max(
                    [int((item.get("prompt_summary") or {}).get("max_tokens", 0) or 0) for item in real_records]
                    or [0]
                ),
                "duration_ms": round(sum(float(item.get("duration_ms") or 0) for item in records), 2),
                "context_char_count": max(
                    [int((item.get("metadata") or {}).get("context_char_count", 0) or 0) for item in records]
                    or [0]
                ),
                "context_truncated": any(bool((item.get("metadata") or {}).get("context_truncated")) for item in records),
            }
        return diagnostics


def _bind_llm_trace_run_id(
    traces: list[dict[str, Any]],
    run_id: str,
) -> list[dict[str, Any]]:
    """Bind in-memory traces to the run before evidence is consumed."""

    bound: list[dict[str, Any]] = []
    for trace in traces:
        copy = dict(trace)
        trace_metadata = copy.get("metadata", {})
        metadata = (
            dict(trace_metadata) if isinstance(trace_metadata, dict) else {}
        )
        copy["run_id"] = run_id
        metadata["run_id"] = run_id
        copy["metadata"] = metadata
        bound.append(copy)
    return bound
