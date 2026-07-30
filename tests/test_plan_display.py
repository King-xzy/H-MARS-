"""Tests for dashboard plan display helpers."""

from hmars.dashboard.plan_display import (
    display_plan_name,
    format_plan_display,
    plan_display_fields,
)


def test_display_plan_name_keeps_id_separate() -> None:
    name = display_plan_name("plan_auction_based_wave_fragile_001")
    fields = plan_display_fields("plan_auction_based_wave_fragile_001")

    assert "拍卖式任务分配方案" in name
    assert "易碎品优先" in name
    assert fields["调度方案编号"].startswith("P-")
    assert fields["方案编号"] == fields["调度方案编号"]
    assert "plan_auction_based_wave_fragile_001" not in fields.values()

    technical = plan_display_fields(
        "plan_auction_based_wave_fragile_001",
        include_technical=True,
    )
    assert technical["技术原始标识"] == "plan_auction_based_wave_fragile_001"


def test_display_plan_name_for_llm_guided() -> None:
    assert "大模型策略引导" in display_plan_name("plan_llm_guided_weighted_001")


def test_format_plan_display_uses_stable_short_reference() -> None:
    first = format_plan_display("global_game_balanced__opt_r1_abc")
    second = format_plan_display("global_game_balanced__opt_r1_abc")

    assert first == second
    assert "博弈均衡全局调度方案" in first
    assert "P-" in first
    assert "global_game_balanced" not in first
