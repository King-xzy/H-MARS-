"""Tests for dashboard Plotly chart builders."""

from plotly.graph_objects import Figure

from hmars.dashboard.charts import (
    make_agent_opinion_chart,
    make_metrics_bar_chart,
    make_robot_path_figure,
    make_simulation_animation_figure,
    make_warehouse_map_figure,
)


def test_make_warehouse_map_figure_returns_figure():
    figure = make_warehouse_map_figure({})
    assert isinstance(figure, Figure)


def test_make_metrics_bar_chart_returns_figure():
    figure = make_metrics_bar_chart({"completion_rate": 1.0})
    assert isinstance(figure, Figure)


def test_make_agent_opinion_chart_returns_figure():
    figure = make_agent_opinion_chart([{"position": "support"}, {"position": "oppose"}])
    assert isinstance(figure, Figure)


def test_empty_robot_path_returns_figure():
    figure = make_robot_path_figure({})
    assert isinstance(figure, Figure)


def test_make_simulation_animation_figure_uses_plotly_frames():
    figure = make_simulation_animation_figure(
        {
            "frames": [
                {
                    "time_step": 1,
                    "robot_states": [
                        {
                            "robot_id": "robot_001",
                            "position": {"x": 1, "y": 1},
                            "battery": 90,
                            "status": "busy",
                            "current_task_id": "task_001",
                        }
                    ],
                    "task_states": [],
                    "active_events": [],
                },
                {
                    "time_step": 2,
                    "robot_states": [
                        {
                            "robot_id": "robot_001",
                            "position": {"x": 2, "y": 1},
                            "battery": 89,
                            "status": "busy",
                            "current_task_id": "task_001",
                        }
                    ],
                    "task_states": [],
                    "active_events": [],
                },
            ],
            "replan_triggers": [{"time_step": 2, "reason": "test"}],
            "replan_results": [{"reason": "test", "old_plan_id": "p1", "new_plan_id": "p2", "success": True}],
        }
    )

    assert isinstance(figure, Figure)
    assert len(figure.frames) == 2
    assert figure.layout.updatemenus
    assert figure.layout.sliders


def test_make_simulation_animation_figure_handles_missing_frames():
    figure = make_simulation_animation_figure({})

    assert isinstance(figure, Figure)
    assert len(figure.frames) == 0


def test_simulation_sampling_preserves_late_event_frame():
    frames = []
    for time_step in range(320):
        frames.append(
            {
                "time_step": time_step,
                "robot_states": [{"robot_id": "robot_001", "position": {"x": time_step % 10, "y": 1}, "status": "busy", "battery": 80}],
                "task_states": [],
                "active_events": [{"event_id": "late", "event_type": "battery_drop", "affected_robot_ids": ["robot_001"]}] if time_step == 310 else [],
            }
        )
    figure = make_simulation_animation_figure({"frames": frames})
    assert len(figure.frames) <= 300
    assert any(frame.name == "310" for frame in figure.frames)


def test_warehouse_map_uses_block_shapes_and_auto_viewport():
    summary = {
        "warehouse_map": {"width": 100, "height": 100, "obstacles": [{"x": 2, "y": 2}], "workstations": [{"x": 8, "y": 8}]},
        "shelves": [{"shelf_id": "s1", "position": {"x": 4, "y": 4}}],
        "robots": [{"robot_id": "r1", "position": {"x": 3, "y": 3}, "status": "idle", "battery": 90}],
    }
    figure = make_warehouse_map_figure(summary)
    assert len(figure.layout.shapes) >= 3
    assert figure.layout.xaxis.range[1] < 20
