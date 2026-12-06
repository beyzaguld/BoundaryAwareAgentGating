"""AGRA (Çağrı): simulated pilot (simulation, not real users).
Run: python -m pytest tests/test_agra_sim_pilot.py  or  python tests/test_agra_sim_pilot.py"""
import random
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agra_cagri import sim_pilot as P  # noqa: E402
from agra_cagri.materials import load_materials  # noqa: E402
from prototype.gate_adapter import load_configs  # noqa: E402
from prototype.scenarios import load_cases  # noqa: E402

CASES, CFGS = load_cases(), load_configs()
BLOCKS, SCHEDULE = load_materials()
SENS = P.item_sensitivity(CASES, CFGS, BLOCKS)


def acc(model, gate):
    return SENS[(SENS["model"] == model) & (SENS["gate"] == gate)]["accuracy"]


def test_sensitivity_sanity_checks():
    assert (acc("adaptive", "B1") == 1).all() and (acc("adaptive", "C1") == 1).all() and (acc("adaptive", "C2") == 1).all()
    assert (acc("static_tier", "C1") == 1).all()      # C1's own logic predicts C1 perfectly
    assert (acc("always_ask", "B1") == 1).all()       # B1 asks about everything


def test_items_separate_c1_from_c2_for_the_static_tier_model():
    assert acc("static_tier", "C2").mean() < acc("static_tier", "C1").mean()


def one_participant(i, tmp):
    p = P.participants(SCHEDULE, random.Random(1))[i]
    P.run_participant(p, CASES, CFGS, BLOCKS, Path(tmp), random.Random(2))
    return p


def test_a_participant_produces_three_complete_blocks():
    with tempfile.TemporaryDirectory() as tmp:
        p = one_participant(0, tmp)
        for pos in (1, 2, 3):
            sid = f"{p['participant']}_b{pos}"
            log = pd.read_csv(Path(tmp) / f"{sid}.csv")
            pred = pd.read_csv(Path(tmp) / f"{sid}_predictions.csv")
            assert len(log) == 12 and len(pred) == 6
            assert pred["confidence"].between(1, 5).all()
            assert set(pred["gate"]) == {p[f"gate{pos}"]}


def test_only_the_undo_group_undoes():
    for i in range(4):
        with tempfile.TemporaryDirectory() as tmp:
            p = one_participant(i, tmp)
            undone = sum(pd.read_csv(f)["undone"].sum() for f in Path(tmp).glob("P??_b?.csv"))
            if p["undo_group"] == "no_undo":
                assert undone == 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
