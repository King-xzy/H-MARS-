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
    assert len(figure.frames) <= 120
    assert any(frame.name == "310" for frame in figure.frames)


def test_lightweight_playback_focuses_one_robot_path_and_disables_full_redraw():
    simulation = {
        "frames": [
            {
                "time_step": 1,
                "robot_states": [
                    {"robot_id": "robot_001", "position": {"x": 1, "y": 1}, "status": "busy", "current_task_id": "t1", "next_target": {"x": 2, "y": 1}},
                    {"robot_id": "robot_002", "position": {"x": 1, "y": 2}, "status": "busy", "current_task_id": "t2", "next_target": {"x": 2, "y": 2}},
                ],
                "task_states": [],
                "active_events": [],
            }
        ]
    }

    figure = make_simulation_animation_figure(simulation)

    assert figure.layout.meta["selected_robot_count"] == 1
    assert len(figure.frames[0].data[3].x) == 3
    assert figure.layout.updatemenus[0].buttons[0].args[1]["frame"]["redraw"] is False


def test_advanced_all_paths_can_show_every_robot_without_changing_default():
    simulation = {
        "frames": [
            {
                "time_step": 1,
                "robot_states": [
                    {"robot_id": "robot_001", "position": {"x": 1, "y": 1}, "status": "busy", "current_task_id": "t1", "next_target": {"x": 2, "y": 1}},
                    {"robot_id": "robot_002", "position": {"x": 1, "y": 2}, "status": "busy", "current_task_id": "t2", "next_target": {"x": 2, "y": 2}},
                ],
                "task_states": [],
                "active_events": [],
            }
        ]
    }

    figure = make_simulation_animation_figure(
        simulation,
        layer_options={"lightweight_mode": False, "path_scope": "all", "show_all_paths": True},
    )

    assert figure.layout.meta["selected_robot_count"] == 2
    assert figure.layout.meta["show_all_paths"] is True
    assert len(figure.frames[0].data[3].x) == 6


def test_sampling_preserves_late_robot_state_change():
    frames = []
    for time_step in range(200):
        frames.append(
            {
                "time_step": time_step,
                "robot_states": [
                    {
                        "robot_id": "robot_001",
                        "position": {"x": time_step % 10, "y": 1},
                        "status": "fault" if time_step == 190 else "busy",
                        "current_task_id": "task_001",
                        "battery": 80,
                    }
                ],
                "task_states": [],
                "active_events": [],
            }
        )

    figure = make_simulation_animation_figure({"frames": frames})

    assert any(frame.name == "190" for frame in figure.frames)


def test_lightweight_sampling_hard_caps_frequent_state_changes():
    frames = [
        {
            "time_step": time_step,
            "robot_states": [
                {
                    "robot_id": "robot_001",
                    "position": {"x": time_step % 10, "y": 1},
                    "status": "busy",
                    "current_task_id": f"task_{time_step}",
                    "battery": 80,
                }
            ],
            "task_states": [],
            "active_events": [],
        }
        for time_step in range(200)
    ]

    figure = make_simulation_animation_figure({"frames": frames})

    assert len(figure.frames) <= 120
    assert figure.frames[0].name == "0"
    assert figure.frames[-1].name == "199"


def test_hidden_labels_remove_robot_text():
    figure = make_simulation_animation_figure(
        {
            "frames": [
                {
                    "time_step": 1,
                    "robot_states": [
                        {
                            "robot_id": "robot_001",
                            "position": {"x": 1, "y": 1},
                            "status": "busy",
                            "current_task_id": "task_001",
                        }
                    ],
                    "task_states": [],
                    "active_events": [],
                }
            ]
        },
        layer_options={"show_labels": False},
    )

    robot_trace = figure.frames[0].data[0]
    assert robot_trace.mode == "markers"
    assert robot_trace.text is None


def test_replan_path_highlight_and_history_never_reveal_future():
    simulation = {
        "frames": [
            {
                "time_step": 0,
                "plan_id": "plan_a",
                "robot_states": [
                    {
                        "robot_id": "robot_001",
                        "position": {"x": 0, "y": 0},
                        "status": "busy",
                        "current_task_id": "task_001",
                        "next_target": {"x": 1, "y": 0},
                    }
                ],
                "task_states": [],
                "active_events": [],
            },
            {
                "time_step": 1,
                "plan_id": "plan_b",
                "robot_states": [
                    {
                        "robot_id": "robot_001",
                        "position": {"x": 1, "y": 0},
                        "status": "busy",
                        "current_task_id": "task_001",
                        "next_target": {"x": 1, "y": 1},
                    }
                ],
                "task_states": [],
                "active_events": [],
            },
            {
                "time_step": 2,
                "plan_id": "plan_b",
                "robot_states": [
                    {
                        "robot_id": "robot_001",
                        "position": {"x": 1, "y": 1},
                        "status": "busy",
                        "current_task_id": "task_001",
                        "next_target": {"x": 2, "y": 1},
                    }
                ],
                "task_states": [],
                "active_events": [],
            },
        ],
        "replan_triggers": [
            {
                "time_step": 1,
                "event_id": "event_1",
                "reason": "blocked aisle",
                "affected_robot_ids": ["robot_001"],
            }
        ],
        "replan_results": [
            {
                "success": True,
                "old_plan_id": "plan_a",
                "new_plan_id": "plan_b",
                "metadata": {
                    "time_step": 1,
                    "event_id": "event_1",
                    "execution_plan_applied": True,
                },
            }
        ],
    }

    figure = make_simulation_animation_figure(
        simulation,
        layer_options={"show_history_paths": True},
    )

    assert figure.frames[1].data[3].line.color == "#f97316"
    assert figure.frames[1].data[3].line.dash == "dash"
    assert len(figure.frames[0].data[-1].x) == 0
    assert len(figure.frames[1].data[-1].x) > 0


def test_warehouse_map_uses_block_shapes_and_auto_viewport():
    summary = {
        "warehouse_map": {"width": 100, "height": 100, "obstacles": [{"x": 2, "y": 2}], "workstations": [{"x": 8, "y": 8}]},
        "shelves": [{"shelf_id": "s1", "position": {"x": 4, "y": 4}}],
        "robots": [{"robot_id": "r1", "position": {"x": 3, "y": 3}, "status": "idle", "battery": 90}],
    }
    figure = make_warehouse_map_figure(summary)
    assert len(figure.layout.shapes) >= 3
    assert figure.layout.xaxis.range[1] < 20
