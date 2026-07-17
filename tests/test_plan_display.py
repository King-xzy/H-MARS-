"""Tests for dashboard plan display helpers."""

from hmars.dashboard.plan_display import display_plan_name, plan_display_fields


def test_display_plan_name_keeps_id_separate() -> None:
    name = display_plan_name("plan_auction_based_wave_fragile_001")
    fields = plan_display_fields("plan_auction_based_wave_fragile_001")

    assert "拍卖式任务分配方案" in name
    assert "易碎品优先" in name
    assert fields["方案编号"] == "plan_auction_based_wave_fragile_001"


def test_display_plan_name_for_llm_guided() -> None:
    assert "大模型建议引导" in display_plan_name("plan_llm_guided_weighted_001")
