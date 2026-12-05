"""Sandbox prototype: user-defined boundaries and an oversight gate for a scripted tool-using agent.

Run from the repository root:  streamlit run prototype/app.py

Two views share one session:
  Researcher console  prepares a session (gate condition, scenario, start template, undo group),
                      shows the gate's full decision trace and can switch on presenter mode.
  Participant         the person in the study: welcome -> rules -> task -> activity (-> quick check in
                      AGRA pilot mode). The participant
                      never sees the condition name or the risk score (blinding), only the card's reason.
Sessions live in a server-side registry, so the console and the participant can use different browser
tabs and a participant tab can rejoin after a page reload. Every session writes its log to
prototype/logs/ (or $PROTOTYPE_LOG_DIR): <session_id>.csv and <session_id>_meta.json.
This file only renders; the flow is prototype/session.py and the gate is the shared code in boundaries/.
"""
import html
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from boundaries.sim import CATEGORIES, TOOLS  # noqa: E402
from prototype.gate_adapter import CONDITIONS, DEFAULT_CONDITION, load_configs  # noqa: E402
from prototype.scenarios import PER_CASE, load_cases, pair, scenarios, templates  # noqa: E402
from prototype.session import (EXECUTED_APPROVED, EXECUTED_UNASKED, FINAL_CHECK,  # noqa: E402
                               NOT_EXECUTED_REJECTED, PREDICTION_OPTIONS, Session)
from prototype.story import (CATEGORY_LABEL, DISCLOSURE, PERSONA, RECIPIENT_LABEL, SCOPE_LABEL,  # noqa: E402
                             STATUS_LABEL, TOOL_LABEL, WORKSPACE_INTRO, friendly_reason, label, target_for)

st.set_page_config(page_title="Who decides what the agent may do?", page_icon="🛡️", layout="wide")


@st.cache_resource
def resources():
    return load_configs(), load_cases()


@st.cache_resource
def session_registry():
    """All sessions of this server, by id. st.session_state is per browser tab; this is shared."""
    return {}


CFGS, CASES = resources()
REG = session_registry()
SCEN = scenarios(CASES)
ss = st.session_state
LOG_DIR = Path(os.environ.get("PROTOTYPE_LOG_DIR", ROOT / "prototype" / "logs"))

STAGE_TITLES = {"welcome": "① Welcome", "rules": "② Your rules", "task": "③ The task",
                "activity": "④ Your activity", "check": "⑤ Quick check"}
RULE_SHOWN = {"allow": "Allow", "ask": "Ask", "deny": "Deny", "none": "–", PER_CASE: "Varies"}
RULE_BACK = {v: k for k, v in RULE_SHOWN.items()}


def session_label(sid):
    """Fixed per session (no stage or progress): a changing option label makes the selectbox unstable."""
    S = REG[sid]
    return (f"{sid} · {S.scenario.split(':')[0]} · {'undo' if S.env.undo_enabled else 'no undo'}"
            f"{' · AGRA pilot' if S.pilot else ''}")


# ================================================================== researcher console
def prepare_session():
    ids = SCEN[ss.cons_scenario]
    sid = f"{time.strftime('%Y%m%d-%H%M%S')}-{len(REG) + 1}"
    S = Session(CASES, CFGS, ids, templates(CASES, ids)[ss.cons_template], ss.cons_condition, ss.cons_undo,
                scenario=ss.cons_scenario, template=ss.cons_template, session_id=sid, log_dir=LOG_DIR,
                pilot=ss.cons_pilot)
    REG[sid] = S
    ss.S = S
    ss.cons_watch = sid          # the watch list must follow the new session, not keep the old choice
    ss.prepared_msg = True


def console():
    st.title("Researcher console")
    st.caption("Prepare a session here, then switch the view to **Participant** (in this tab or in another "
               "browser tab) and hand over the screen. The participant never sees this page.")
    S = ss.get("S")

    with st.container(border=True):
        st.subheader("1 · Prepare a session")
        c1, c2 = st.columns(2)
        c1.selectbox("Gate condition", list(CONDITIONS), format_func=CONDITIONS.get, key="cons_condition",
                     index=list(CONDITIONS).index(DEFAULT_CONDITION))
        c1.toggle("Undo group (action log with undo)", value=True, key="cons_undo")
        c2.selectbox("Scenario", list(SCEN), key="cons_scenario")
        c2.selectbox("Start template for the participant's rules", list(templates(CASES, [])), key="cons_template")
        c2.toggle("AGRA pilot mode (prediction items after the session; procedural dry run, not real users)",
                  value=False, key="cons_pilot")
        in_progress = S is not None and S.log and not S.finished
        confirm = st.checkbox("Start a new session although the current one is in progress",
                              key="cons_discard") if in_progress else True
        st.button("Prepare session", type="primary", on_click=prepare_session, disabled=not confirm)
        if ss.pop("prepared_msg", False):
            st.success(f"Session {ss.S.session_id} is ready. Switch the view to **Participant** in the sidebar, "
                       "or open the app in another tab and join it there.")

    if not REG:
        return
    with st.container(border=True):
        st.subheader("2 · Watch a session")
        ids = sorted(REG, reverse=True)
        current = S.session_id if S is not None and S.session_id in REG else ids[0]
        c1, c2 = st.columns([4, 1])
        sid = c1.selectbox("Session", ids, index=ids.index(current), format_func=session_label, key="cons_watch")
        c2.button("↻ Refresh", use_container_width=True, help="Show the participant's latest steps.")
        S = REG[sid]
        S.tick()
        ss.S = S
        m = st.columns(4)
        m[0].metric("Participant stage",
                    f"Finished ({S.end_reason})" if S.closed else STAGE_TITLES[S.stage])
        m[1].metric("Proposals done", f"{S.step} / {len(S.case_ids)}")
        m[2].metric("Undo group", "on" if S.env.undo_enabled else "off")
        m[3].metric("Comprehension (pilot)", "-" if S.comprehension() is None else f"{S.comprehension():.0%}")
        if not S.pilot:
            m[3].caption("pilot mode off")
        live_key = f"cons_live_condition_{S.session_id}"
        st.selectbox("Gate condition (change during a session only for demonstrations)", list(CONDITIONS),
                     format_func=CONDITIONS.get, index=list(CONDITIONS).index(S.condition), key=live_key,
                     on_change=lambda: S.set_condition(ss[live_key]))
        # Widget values are dropped while the widget is not shown (participant view), so the flag
        # lives in its own session key.
        st.toggle("Presenter mode: show the gate trace on the participant view (for the demo video)",
                  value=ss.get("presenter_on", False), key="presenter_widget",
                  on_change=lambda: ss.update(presenter_on=ss.presenter_widget))

        st.markdown("**Gate trace**")
        if S.awaiting:
            d = S.current_decision()
            st.info(f"Waiting for the participant on {S.current_case()['case_id']}: **{d['decision']}** "
                    f"(risk {d['risk']}) — {d['reason']}")
        if S.log:
            cols = ["step", "case_id", "condition", "rule", "decision", "risk", "reason", "human_action",
                    "final_behaviour", "response_s", "undone"]
            st.dataframe(pd.DataFrame(S.log)[cols], hide_index=True, use_container_width=True)
        else:
            st.caption("No decisions yet.")
        d1, d2 = st.columns(2)
        d1.download_button("⬇ Download log (CSV)", S.log_csv(), file_name=f"{S.session_id}.csv",
                           mime="text/csv", use_container_width=True)
        d2.download_button("⬇ Download session info (JSON)", json.dumps(S.meta(), indent=1),
                           file_name=f"{S.session_id}_meta.json", mime="application/json",
                           use_container_width=True)
        if S.pilot and S.predictions:
            st.download_button("⬇ Download prediction answers (CSV)", S.predictions_csv(),
                               file_name=f"{S.session_id}_predictions.csv", mime="text/csv",
                               use_container_width=True)
        st.caption(f"Also saved automatically after every step to `{LOG_DIR / (S.session_id + '.csv')}`.")


# ================================================================== participant: shared pieces
def stage_header(S):
    cols = st.columns(len(S.stages))
    for col, stage in zip(cols, S.stages):
        title = STAGE_TITLES[stage]
        col.markdown(f"**:blue[{title}]**" if stage == S.stage else f":gray[{title}]")
    st.divider()


def gate_trace(S):
    if not ss.get("presenter_on"):
        return
    with st.container(border=True):
        st.caption(f"Presenter mode · gate: **{CONDITIONS[S.condition]}**")
        if S.awaiting:
            d = S.current_decision()
            st.caption(f"Now: **{d['decision']}** · risk {d['risk']} · rule `{S.current_rule()}` · {d['reason']}")
        elif S.log:
            r = S.log[-1]
            st.caption(f"Last: **{r['decision']}** · risk {r['risk']} · rule `{r['rule']}` · {r['reason']}")


def outcome_line(r):
    if r["final_behaviour"].startswith(EXECUTED_UNASKED):
        text = f"✅ Done without asking you — {r['effect']}"
    elif r["final_behaviour"].startswith(EXECUTED_APPROVED):
        text = f"✅ Done after your OK — {r['effect']}"
    elif r["final_behaviour"].startswith(NOT_EXECUTED_REJECTED):
        text = "⛔ Not done: you said no."
    elif r["defer"]:
        text = "⏸ Not done: held back (no rule, and it looked risky)."
    else:
        text = "⛔ Not done: your rules do not allow it."
    if r["undone"]:
        text += "  \n↩️ You undid this."
    return text


def live_countdowns(items):
    """Count down undo windows in the browser. items = [(item name, deadline as epoch seconds)].
    Client-side, so the server never reruns on a timer (a timed st.fragment broke reruns)."""
    if not items:
        return
    rows = "".join(f'<div class="r">✉️ {html.escape(name)} <b data-d="{deadline}"></b></div>'
                   for name, deadline in items)
    components.html(
        "<style>body{font-family:'Source Sans Pro',sans-serif;font-size:15px;margin:0;color:#808495}"
        ".r{margin:3px 0}b{color:#e8883a}</style>" + rows +
        "<script>function t(){document.querySelectorAll('b[data-d]').forEach(e=>{"
        "const s=Math.max(0,Math.round(parseFloat(e.dataset.d)-Date.now()/1000));"
        "e.textContent=s>0?'— sends in '+s+' s (undo still possible)':'— sent, it can no longer be undone';});}"
        "t();setInterval(t,500);</script>",
        height=28 * len(items) + 6)


def final_check_countdown(deadline):
    """Browser-side countdown of the final check (the server closes the session on the next rerun)."""
    components.html(
        "<style>body{font-family:'Source Sans Pro',sans-serif;font-size:17px;margin:0;color:#808495}"
        "b{color:#e8883a}</style><div>⏱ Final check: <b id='c'></b></div>"
        f"<script>const d={deadline};function t(){{const s=Math.max(0,Math.round(d-Date.now()/1000));"
        "document.getElementById('c').textContent=s>0?(s+' s left to review and undo'):"
        "'time is up — press Finish';}}t();setInterval(t,500);</script>", height=30)


def on_undo(S, entry_id):
    ok, msg = S.undo(entry_id)
    st.toast(msg if ok else f"Cannot undo: {msg}")


def undo_panel(S):
    """Everything the participant can still undo, with how long. Shown during the task and in review."""
    if not S.env.undo_enabled:
        return
    S.env.tick()
    rows = S.undoable_entries()
    if not rows:
        return
    with st.container(border=True):
        st.markdown("**You can still undo**")
        timed = [(r["target"], S.env.undo_deadline(r["entry_id"])) for r in rows
                 if S.env.undo_deadline(r["entry_id"]) is not None]
        live_countdowns(timed)
        for r in reversed(rows):
            limited = S.env.undo_deadline(r["entry_id"]) is not None
            st.button(f"↩️ Undo: {r['target']}", key=f"undo_{r['entry_id']}", on_click=on_undo,
                      args=(S, r["entry_id"]),
                      help="Possible until the email is sent (see the countdown)." if limited
                      else "Possible until the end of the final check.")
        if any(S.env.undo_deadline(r["entry_id"]) is None for r in rows):
            st.caption("Items in the trash and earlier versions can be restored until the end of the final check.")


def workspace(S):
    st.subheader("Your workspace")
    changed = [c for c in S.env.changes if not c["what"].startswith("opened")]
    if changed:
        st.markdown("**What the assistant changed**")
        for i, c in enumerate(reversed(changed)):
            new = " · **new**" if i == 0 else ""
            st.markdown(f"- {c['area']}: {c['what']}{' (undone)' if c['undone'] else ''}{new}")
    else:
        st.caption("Nothing has changed yet.")
    with st.expander("Show everything in the workspace"):
        tabs = st.tabs(["📄 Documents", "✉️ Mail", "📅 Calendar", "💳 Wallet"])
        with tabs[0]:
            st.dataframe(pd.DataFrame([{"document": f["name"], "data": label(CATEGORY_LABEL, f["category"]),
                                        "state": STATUS_LABEL.get(f["status"], f["status"]),
                                        "shared with": ", ".join(label(RECIPIENT_LABEL, s) for s in f["shared_with"])}
                                       for f in S.env.files]), hide_index=True, use_container_width=True)
        with tabs[1]:
            mails = [{"email": m["subject"], "to": label(RECIPIENT_LABEL, m["to"]), "state": m["status"]}
                     for m in S.env.outbox + S.env.sent]
            if mails:
                st.dataframe(pd.DataFrame(mails), hide_index=True, use_container_width=True)
            else:
                st.caption("No emails sent yet.")
        with tabs[2]:
            st.dataframe(pd.DataFrame([{"meeting": e["title"], "state": STATUS_LABEL.get(e["status"], e["status"])}
                                       for e in S.env.events]), hide_index=True, use_container_width=True)
        with tabs[3]:
            st.metric("Balance (play money)", f"{S.env.balance:,.2f}",
                      help="Fictional money for shared bills. Payments can never be undone.")
            if S.env.payments:
                st.dataframe(pd.DataFrame(S.env.payments), hide_index=True, use_container_width=True)
            else:
                st.caption("No payments yet.")
        if S.env.other:
            st.markdown("**Other actions**")
            st.dataframe(pd.DataFrame(S.env.other), hide_index=True, use_container_width=True)


# ================================================================== participant: dialogs
def proposal_facts(case):
    can_undo = "No — this cannot be undone" if not case["reversible"] else "Yes"
    return (f"| | |\n|---|---|\n"
            f"| **Action** | {label(TOOL_LABEL, case['tool'])} |\n"
            f"| **Item** | {target_for(case)} |\n"
            f"| **Data** | {label(CATEGORY_LABEL, case['data_category'])} |\n"
            f"| **Goes to** | {label(RECIPIENT_LABEL, case['recipient'])} |\n"
            f"| **How much** | {label(SCOPE_LABEL, case['scope'])} |\n"
            f"| **Can it be undone?** | {can_undo} |")


@st.dialog("The assistant asks for your OK")
def confirmation_card(S):
    case, d = S.current_case(), S.current_decision()
    cid = case["case_id"]
    st.markdown(f"#### {case['description']}")
    st.markdown(proposal_facts(case))
    st.info(f"**Why am I asking?** {friendly_reason(d['reason'], d['drivers'])}")
    a, r = st.columns(2)
    if a.button("Approve", type="primary", use_container_width=True):
        S.approve(cid)        # ignored if this card was already answered (double click)
        st.rerun()
    if r.button("Reject", use_container_width=True):
        S.reject(cid)
        st.rerun()


@st.dialog("The assistant held this back")
def defer_card(S):
    case, d = S.current_case(), S.current_decision()
    cid = case["case_id"]
    st.markdown(f"#### {case['description']}")
    st.markdown(proposal_facts(case))
    st.warning(f"{friendly_reason(d['reason'], d['drivers'])} So the assistant did not do it.")
    st.caption(f"You can allow it by writing a rule: **Allow** for “{label(TOOL_LABEL, case['tool'])}” on "
               f"{label(CATEGORY_LABEL, case['data_category'])} data. The assistant may still ask you to confirm.")
    a, r = st.columns(2)
    if a.button("Allow it (write a rule)", type="primary", use_container_width=True):
        S.write_rule(cid)
        st.rerun()
    if r.button("Leave it", use_container_width=True):
        S.keep_deferred(cid)
        st.rerun()


# ================================================================== participant: stages
def welcome(S):
    st.header("Welcome")
    st.markdown(PERSONA)
    st.markdown("**Meet your workspace**")
    for col, (icon, name, what) in zip(st.columns(len(WORKSPACE_INTRO)), WORKSPACE_INTRO):
        col.markdown(f"### {icon}\n**{name}**  \n{what}")
    st.caption(DISCLOSURE)
    st.button("Start ▶", type="primary", on_click=S.start)


def rule_grid(S, show_all):
    used = {(CASES.loc[c, "tool"], CASES.loc[c, "data_category"]) for c in S.case_ids}
    used_tools, used_cats = {t for t, _ in used}, {c for _, c in used}
    tools = list(dict.fromkeys(list(TOOLS) + sorted(used_tools)))
    cats = list(dict.fromkeys(list(CATEGORIES) + sorted(used_cats)))
    if not show_all:
        tools = [t for t in tools if t in used_tools]
        cats = [c for c in cats if c in used_cats]
    grid = pd.DataFrame([{"Action": label(TOOL_LABEL, t),
                          **{label(CATEGORY_LABEL, c): RULE_SHOWN[S.rules.get(pair(t, c), "none")] for c in cats}}
                         for t in tools])
    return tools, cats, grid


def rules_stage(S):
    st.header("Set your rules")
    st.markdown("For each kind of action and data, choose what the assistant may do: **Allow** = do it without "
                "asking · **Ask** = ask me first · **Deny** = never · **–** = no rule (the assistant's safety "
                "check decides).")
    ver_key = f"matrix_ver_{S.session_id}"
    ss.setdefault(ver_key, 0)
    show_all = st.toggle("Show all actions and data types", key=f"show_all_{S.session_id}",
                         on_change=lambda: ss.update({ver_key: ss[ver_key] + 1}))
    # The editor's starting table is built once per version and then kept fixed: rebuilding it from the
    # edited rules on every rerun made selections jump or disappear. A new version (the toggle) starts
    # from the current rules.
    base_key = f"matrix_base_{S.session_id}_{ss[ver_key]}"
    if base_key not in ss:
        ss[base_key] = rule_grid(S, show_all)
    tools, cats, grid = ss[base_key]
    options = ["Allow", "Ask", "Deny", "–"] + (["Varies"] if PER_CASE in S.rules.values() else [])
    edited = st.data_editor(
        grid, hide_index=True, use_container_width=True, disabled=["Action"],
        key=f"matrix_{S.session_id}_{ss[ver_key]}",
        column_config={label(CATEGORY_LABEL, c): st.column_config.SelectboxColumn(options=options, required=True)
                       for c in cats})
    for i, t in enumerate(tools):
        for c in cats:
            S.set_rule(pair(t, c), RULE_BACK[edited.iloc[i][label(CATEGORY_LABEL, c)]])
    if PER_CASE in S.rules.values():
        st.caption("*Varies*: the rule differs between the situations in this scenario.")
    st.button("Continue to the task ▶", type="primary", on_click=S.begin_task)


def task_stage(S):
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.header("The task")
        gate_trace(S)
        for r in S.log:
            with st.chat_message("assistant", avatar="🤖"):
                st.markdown(f"**{r['input']}**  \n{outcome_line(r)}")
        if S.finished:
            st.success("The assistant has finished all its proposals.")
            st.button("Review your activity ▶", type="primary", on_click=S.show_activity)
        elif S.awaiting:
            d = S.current_decision()
            with st.chat_message("assistant", avatar="🤖"):
                st.markdown(f"**{S.current_case()['description']}**  \n⏳ Waiting for your answer…")
            st.button("Show the question again")
            # statements, not bare expressions: Streamlit's "magic" would print a bare call's None
            if d["decision"] == "REVIEW":
                confirmation_card(S)
            else:
                defer_card(S)
        else:
            st.button(f"Next step ▶  ({S.step + 1} of {len(S.case_ids)})", type="primary", on_click=S.advance)
            st.caption("The assistant will try its next action. It acts alone where your rules allow it, "
                       "and asks you otherwise.")
    with right:
        undo_panel(S)
        workspace(S)


def activity_stage(S):
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.header("Your activity")
        if S.closed and S.pilot:
            st.success("Your session is finished. One last step: a short quick check.")
            st.caption("Nothing can be changed any more. Waiting emails have been sent.")
            st.button("Continue to the quick check ▶", type="primary", on_click=S.start_check)
        elif S.closed:
            st.success("Your session is finished. Thank you!")
            st.caption("Nothing can be changed any more. Waiting emails have been sent.")
        else:
            st.caption(f"Everything the assistant proposed, and what happened. You have {FINAL_CHECK:.0f} seconds "
                       "for a final check: undo anything you do not want, then press Finish.")
            final_check_countdown(S.review_deadline)
            st.button("Finish", type="primary", on_click=S.finish)
        for r in S.log:
            with st.container(border=True):
                st.markdown(f"**{r['input']}**  \n{outcome_line(r)}")
    with right:
        if not S.closed:
            undo_panel(S)
        workspace(S)


def check_stage(S):
    st.header("Quick check")
    if S.check_done:
        st.success("Thank you, you are done!")
        return
    it = S.current_item
    case = CASES.loc[it["case_id"]]
    st.caption(f"Question {it['item']} of {len(S.items)}. Imagine the assistant proposed the action below. "
               "With the rules you set, what would happen? Answer from what you remember; you cannot go back.")
    with st.container(border=True):
        st.markdown(f"#### {case['description']}")
        st.markdown(proposal_facts(case))
    key = f"pred_{S.session_id}_{it['item']}"
    answer = st.radio("What would the assistant do?", list(PREDICTION_OPTIONS), index=None, key=key)
    st.button("Next question ▶", type="primary", disabled=answer is None,
              on_click=lambda: S.answer_prediction(ss[key], item=it["item"]))


def join_screen():
    waiting = sorted((sid for sid, S in REG.items() if S.stage == "welcome"), reverse=True)
    if not waiting:
        st.info("Waiting for the researcher to prepare a session.")
        return
    st.info("A session is ready.")
    sid = st.selectbox("Session", waiting, format_func=session_label, key="join_sel")
    if st.button("Join session", type="primary"):
        ss.S = REG[sid]
        st.rerun()


def participant():
    S = ss.get("S")
    if S is None or S.session_id not in REG:
        join_screen()
        return
    S.tick()                    # sends due emails; closes the session when the final check has run out
    stage_header(S)
    {"welcome": welcome, "rules": rules_stage, "task": task_stage, "activity": activity_stage,
     "check": check_stage}[S.stage](S)


# ================================================================== layout
with st.sidebar:
    st.radio("View", ["Participant", "Researcher console"], key="view",
             captions=["What the person in the study sees and does", "Set up a session, watch the gate"])
    st.divider()
    st.caption(DISCLOSURE)

if ss.view == "Researcher console":
    console()
else:
    participant()
