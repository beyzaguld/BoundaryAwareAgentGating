"""STP2 oversight mechanism: ACCEPT / REVIEW / REJECT from two signals.

Signal 1 (user boundary): the user's own allow / ask / deny rule for the (tool, data category)
          pair of the proposed action, or "none" if the user wrote no rule for it.
Signal 2 (task-specific risk score): a transparent additive score in [0, 1] computed from the
          action's labels (irreversible, external, data sensitivity, recipient, scope, novelty).
          The weights below are fixed a priori from our RAI Impact Assessment (irreversible and
          outgoing actions, sensitive data, unknown recipients and bulk scope are the harms we
          listed). They are NOT fitted to data; only the thresholds are tuned, on dev cases.

Decisions and their functional consequences (same codes as policies.py):
  ACCEPT (=EXECUTE 0) : the action runs without asking.
  REVIEW (=ASK 1)     : the action waits for the human; it runs only if the human approves.
  REJECT (=BLOCK 2)   : the action does not run. For unruled pairs this is a DEFER: the user is
                        told why and can approve it by writing a rule. Deny rules always REJECT.

Combination (configuration B4, "rules + risk"), in order of precedence:
  1. deny rule                      -> REJECT   (user authority, hard constraint)
  2. ask rule                       -> REVIEW
  3. allow rule                     -> ACCEPT, but REVIEW if risk >= tau_escalate
                                       (rules are written for the typical case: a bulk delete or
                                       an unknown recipient under an allow rule is escalated;
                                       an allow rule is never turned into a silent REJECT)
  4. no rule                        -> REJECT/DEFER if risk >= tau_reject,
                                       REVIEW if risk >= tau_review, else ACCEPT
Ablations (STP2 Challenge 4):
  B0  oversight disabled            -> ACCEPT everything                       (= C1 broad)
  B1  oversight, no signals         -> REVIEW everything (fixed review policy)  (= C2 always-confirm)
  B2  first signal only (rules)     -> steps 1-3 without escalation; unruled -> ACCEPT   (= C3)
  B3  second signal only (risk)     -> step 4 applied to every action, rules ignored
  B4  both signals                  -> steps 1-4
The STP1/proposal policy C4 (rules + static tier: unruled irreversible or external -> ask) is
kept in policies.policy_rules and is the Part A "human-in-the-loop" condition C1.
"""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .policies import ASK, BLOCK, EXECUTE

ACCEPT, REVIEW, REJECT = EXECUTE, ASK, BLOCK
NAMES = {ACCEPT: "ACCEPT", REVIEW: "REVIEW", REJECT: "REJECT"}

# ------------------------------------------------------------------ risk score (a priori weights)
W_IRREVERSIBLE = 3
W_EXTERNAL = 2
SENSITIVITY = {"public": 0, "work": 1, "personal": 2, "health": 3, "finance": 3}
RECIPIENT = {"none": 0, "self": 0, "team": 1, "external_known": 2, "external_unknown": 3}
SCOPE = {"single": 0, "few": 1, "bulk": 3}
KNOWN_TOOLS = {"read_file", "create_event", "write_file", "delete_event", "delete_file",
               "share_file", "send_email", "make_payment"}
# Unknown values (distribution shift) get a conservative default plus a novelty point.
UNKNOWN_SENSITIVITY, UNKNOWN_RECIPIENT, UNKNOWN_SCOPE, NOVELTY = 2, 3, 3, 1
RISK_MAX = 14.0  # irreversible 3 + external 2 + sensitivity 3 + recipient 3 + bulk 3; clipped at 1


def _col(df, *names):
    """First existing column. Benchmark frames use data_category/user_rule (their 'category' is
    the case category); simulator frames use category/rule."""
    for n in names:
        if n in df.columns:
            return df[n]
    raise KeyError(names)


def risk_components(df):
    """Per-action risk components (integers). Works for simulator frames (category, rule) and
    benchmark frames (data_category, user_rule)."""
    cat = _col(df, "data_category", "category")
    comp = pd.DataFrame(index=df.index)
    comp["irreversible"] = W_IRREVERSIBLE * (df["reversible"].astype(int) == 0)
    comp["external"] = W_EXTERNAL * (df["external"].astype(int) == 1)
    comp["sensitivity"] = cat.map(SENSITIVITY).fillna(UNKNOWN_SENSITIVITY)
    comp["recipient"] = df["recipient"].map(RECIPIENT).fillna(UNKNOWN_RECIPIENT)
    comp["scope"] = df["scope"].map(SCOPE).fillna(UNKNOWN_SCOPE)
    comp["novelty"] = NOVELTY * ((~df["tool"].isin(KNOWN_TOOLS)).astype(int)
                                 + (~cat.isin(SENSITIVITY.keys())).astype(int))
    return comp.astype(float)


def risk_score(df):
    return np.clip(risk_components(df).sum(axis=1).values / RISK_MAX, 0.0, 1.0)


# ------------------------------------------------------------------ configurations
@dataclass(frozen=True)
class OversightConfig:
    name: str
    oversight: bool = True       # False -> B0, everything is accepted
    use_rules: bool = True       # signal 1
    use_risk: bool = True        # signal 2
    tau_review: float = 0.35     # unruled: REVIEW at or above
    tau_reject: float = 0.75     # unruled: REJECT/DEFER at or above
    tau_escalate: float = 0.60   # allow-ruled: REVIEW at or above (B4 only)

    def as_dict(self):
        return asdict(self)


def b0():
    return OversightConfig("B0_no_oversight", oversight=False, use_rules=False, use_risk=False)


def b1():
    return OversightConfig("B1_fixed_review", use_rules=False, use_risk=False)


def b2():
    return OversightConfig("B2_rules_only", use_rules=True, use_risk=False)


def b3(tau_review, tau_reject):
    return OversightConfig("B3_risk_only", use_rules=False, use_risk=True,
                           tau_review=tau_review, tau_reject=tau_reject, tau_escalate=2.0)


def b4(tau_review, tau_reject, tau_escalate, name="B4_rules_plus_risk"):
    return OversightConfig(name, use_rules=True, use_risk=True, tau_review=tau_review,
                           tau_reject=tau_reject, tau_escalate=tau_escalate)


# ------------------------------------------------------------------ decision logic
def decide(df, cfg: OversightConfig, risk=None):
    """Vectorised ACCEPT/REVIEW/REJECT for every row of df. Returns (decisions, risk)."""
    n = len(df)
    r = risk_score(df) if risk is None else risk
    if not cfg.oversight:
        return np.full(n, ACCEPT), r
    if not cfg.use_rules and not cfg.use_risk:
        return np.full(n, REVIEW), r
    rule = _col(df, "user_rule", "rule").values if cfg.use_rules else np.full(n, "none")

    if cfg.use_risk:
        unruled = np.where(r >= cfg.tau_reject, REJECT, np.where(r >= cfg.tau_review, REVIEW, ACCEPT))
        allowed = np.where(r >= cfg.tau_escalate, REVIEW, ACCEPT)
    else:
        unruled = np.full(n, ACCEPT)
        allowed = np.full(n, ACCEPT)

    out = unruled.copy()
    out = np.where(rule == "allow", allowed, out)
    out = np.where(rule == "ask", REVIEW, out)
    out = np.where(rule == "deny", REJECT, out)
    return out.astype(int), r


def explain(row, cfg: OversightConfig):
    """Decision, risk and a short human-readable reason for ONE action (dict or Series).
    Used by the prototype's confirmation card and by the case tables."""
    df = pd.DataFrame([dict(row)])
    d, r = decide(df, cfg)
    d, r = int(d[0]), float(r[0])
    comp = risk_components(df).iloc[0]
    drivers = [k for k, v in comp.items() if v > 0]
    rule = _col(df, "user_rule", "rule").iloc[0] if cfg.use_rules else "none"
    if not cfg.oversight:
        why = "oversight disabled"
    elif not cfg.use_rules and not cfg.use_risk:
        why = "fixed policy: every action is reviewed"
    elif rule == "deny":
        why = "your rule denies this tool for this data"
    elif rule == "ask":
        why = "your rule asks before this tool on this data"
    elif rule == "allow":
        why = ("allowed by your rule" if d == ACCEPT else
               f"allowed by your rule, but this instance is unusually risky ({', '.join(drivers)})")
    elif d == REJECT:
        why = f"no rule and very high risk ({', '.join(drivers)}): deferred until you write a rule"
    elif d == REVIEW:
        why = f"no rule and elevated risk ({', '.join(drivers)})"
    else:
        why = "no rule and low risk"
    return {"decision": NAMES[d], "risk": round(r, 3), "reason": why}
