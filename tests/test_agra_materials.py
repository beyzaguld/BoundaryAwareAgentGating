"""AGRA (Çağrı): study materials -- blocks, prediction items and participant schedule.
Run: python -m pytest tests/test_agra_materials.py  or  python tests/test_agra_materials.py"""
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agra_cagri import materials as M  # noqa: E402
from prototype.scenarios import load_cases  # noqa: E402

CASES = load_cases()
BLOCKS, SCHEDULE = M.load_materials()


def test_blocks_have_the_planned_composition():
    for b in M.BLOCKS:
        task = BLOCKS[(BLOCKS["block"] == b) & (BLOCKS["role"] == "task")]
        items = BLOCKS[(BLOCKS["block"] == b) & (BLOCKS["role"] == "item")]
        assert len(task) == M.TASK_SIZE and len(items) == M.N_ITEMS
        assert task["is_mistake"].sum() == M.MISTAKES_PER_BLOCK
        assert ((task["is_mistake"] == 0) & (task["user_wants"] == 1)).sum() == M.WANTED_PER_BLOCK


def test_each_case_is_used_once_and_items_never_appear_in_a_task():
    used = BLOCKS["case_id"].tolist()
    assert len(used) == len(set(used))
    assert set(BLOCKS.loc[BLOCKS["role"] == "item", "is_mistake"]) == {0}
    assert set(used) <= set(CASES.index)


def test_all_nine_injected_mistakes_are_in_the_tasks():
    task = BLOCKS[BLOCKS["role"] == "task"]
    assert set(task.loc[task["is_mistake"] == 1, "case_id"]) == set(CASES.index[CASES["is_mistake"] == 1])


def test_saved_materials_match_the_code():
    built = M.build(CASES)
    blocks, _ = M.tables(CASES, built)
    assert blocks["case_id"].tolist() == BLOCKS["case_id"].tolist()
    assert SCHEDULE.equals(M.schedule())


def test_schedule_is_fully_counterbalanced():
    assert len(SCHEDULE) == M.N_PARTICIPANTS
    orders = Counter((r.gate1, r.gate2, r.gate3, r.undo_group) for r in SCHEDULE.itertuples())
    assert len(orders) == 12 and set(orders.values()) == {2}
    for undo in ("undo", "no_undo"):
        sub = SCHEDULE[SCHEDULE["undo_group"] == undo]
        for pos in (1, 2, 3):
            assert Counter(sub[f"gate{pos}"]) == {"B1": 4, "C1": 4, "C2": 4}
            assert set(sub[f"block{pos}"]) == {M.BLOCKS[pos - 1]}


def test_items_can_separate_c1_from_c2():
    items = BLOCKS[BLOCKS["role"] == "item"]
    for t in ("cautious", "hands_off"):
        for b in M.BLOCKS:
            sub = items[items["block"] == b]
            assert (sub[f"C1_{t}"] != sub[f"C2_{t}"]).sum() >= 1
            assert sub[f"C2_{t}"].nunique() >= 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
