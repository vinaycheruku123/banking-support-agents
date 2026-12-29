"""Streamlit dashboard for the banking support agents. Run: streamlit run app.py"""
import json

import pandas as pd
import streamlit as st

from agents import CATEGORIES
from database import STATUSES, SupportDB
from evaluation import confusion, per_category, run_evaluation, summarize
from llm import llm_available, model_name
from workflow import handle_message

st.set_page_config(page_title="Banking Support Agents", page_icon="🏦", layout="wide")
db = SupportDB()

SCENARIOS = {
    "Positive feedback": "Thanks for sorting out my net banking login issue.",
    "Negative feedback": "My debit card replacement still hasn’t arrived.",
    "Ticket status": "Could you check the status of ticket 650932?",
    "Unknown ticket": "Is ticket 999999 closed yet?",
    "Mixed tone": "The agent was lovely, but my refund still has not shown up.",
}


def show_trace(trace: list[dict]) -> None:
    for i, item in enumerate(trace, start=1):
        st.markdown(f"**Step {i}: {item['agent']}**" + (" (fallback used)" if item["fallback"] else ""))
        st.caption("Prompt or database call")
        st.code(item["prompt"], language=None, wrap_lines=True)
        st.caption("Output")
        st.code(item["output"] or "(none)", language=None, wrap_lines=True)
        if item["error"]:
            st.warning(item["error"])


with st.sidebar:
    st.header("Session")
    customer = st.text_input("Customer name", "Vinay")
    st.write(f"Model: `{model_name()}`")
    if not llm_available():
        st.warning("OPENAI_API_KEY is not set. Replies use keyword rules and default sentences.")
    st.divider()
    st.subheader("Test scenarios")
    for label, text in SCENARIOS.items():
        if st.button(label, width="stretch"):
            st.session_state.message = text

st.title("Banking Customer Support Agents")
chat_tab, ticket_tab, log_tab, eval_tab = st.tabs(
    ["Support desk", "Tickets", "Logs and debugging", "Evaluation"])

# ------------------------------------------------------------ Support desk
with chat_tab:
    st.text_area("Customer message", key="message", height=90,
                 placeholder="Type a message, or pick a test scenario on the left.")
    if st.button("Send message", type="primary"):
        text = st.session_state.message.strip()
        if text:
            with st.spinner("Agents are working..."):
                st.session_state.result = handle_message(text, customer, db)
        else:
            st.info("Enter a message first.")

    result = st.session_state.get("result")
    if result:
        st.chat_message("user").write(result["message"].replace("$", "\\$"))
        st.chat_message("assistant").write(result["response"].replace("$", "\\$"))
        left, middle, right = st.columns(3)
        left.markdown(f"**Classification**  \n{result['category']}")
        middle.markdown(f"**Agent path**  \n{' → '.join(result['path'])}")
        right.markdown(f"**Database action**  \n{result['ticket_action']}"
                       + (f" (#{result['ticket_number']})" if result["ticket_number"] else ""))

        with st.expander("Prompt trace"):
            show_trace(result["trace"])

        st.markdown("**Was this handled correctly?**")
        rating = st.feedback("thumbs", key=f"rating_{result['log_id']}")
        if rating is not None:
            db.rate(result["log_id"], "Good" if rating else "Poor")
        if rating == 0:
            right_answer = st.selectbox("Correct category", CATEGORIES)
            if st.button("Save correction"):
                db.add_correction(result["message"], right_answer)
                st.success("Saved. The classifier will use this example from the next message on.")

# ------------------------------------------------------------ Tickets
with ticket_tab:
    tickets = pd.DataFrame(db.list_tickets())
    for column, status in zip(st.columns(3), STATUSES):
        column.metric(status, int((tickets["status"] == status).sum()))
    st.dataframe(tickets, width="stretch", hide_index=True)
    st.subheader("Update a ticket")
    a, b, c = st.columns([2, 2, 1], vertical_alignment="bottom")
    number = a.selectbox("Ticket", tickets["ticket_number"])
    status = b.selectbox("New status", STATUSES)
    if c.button("Update", width="stretch"):
        db.update_status(number, status)
        st.rerun()

# ------------------------------------------------------------ Logs
with log_tab:
    logs = pd.DataFrame(db.list_logs())
    if logs.empty:
        st.info("No interactions yet. Send a message from the Support desk tab.")
    else:
        a, b, c, d = st.columns(4)
        a.metric("Interactions", len(logs))
        b.metric("Agent success rate", f"{logs['success'].mean():.0%}")
        c.metric("Fallback rate", f"{logs['used_fallback'].mean():.0%}")
        d.metric("Tickets created", int(logs["ticket_action"].str.startswith("Created").sum()))
        chosen = st.multiselect("Filter by category", CATEGORIES)
        view = logs[logs["category"].isin(chosen)] if chosen else logs
        st.dataframe(view.drop(columns=["trace"]), width="stretch", hide_index=True)
        if not view.empty:
            st.subheader("Inspect one interaction")
            labels = dict(zip(view["id"], view["message"]))
            log_id = st.selectbox("Interaction", view["id"], format_func=lambda i: f"{i}: {labels[i][:80]}")
            show_trace(json.loads(view.set_index("id").loc[log_id, "trace"]))

# ------------------------------------------------------------ Evaluation
with eval_tab:
    st.write("Runs the labelled test cases on a temporary database, so live tickets are not affected.")
    if st.button("Run evaluation"):
        bar = st.progress(0.0, "Running test cases...")
        st.session_state.evaluation = run_evaluation(progress=bar.progress)
        bar.empty()
    report = st.session_state.get("evaluation")
    if report is not None:
        summary = summarize(report)
        for column, name in zip(st.columns(4), list(summary)[1:5]):
            column.metric(name, summary[name])
        left, right = st.columns(2)
        left.markdown("**Precision and recall**")
        left.dataframe(per_category(report), hide_index=True)
        right.markdown("**Confusion matrix** (rows: expected, columns: predicted)")
        right.dataframe(confusion(report))
        st.markdown("**Other measures**")
        st.dataframe(pd.DataFrame(list(summary.items())[5:], columns=["Measure", "Value"]), hide_index=True)
        st.markdown("**All test cases**")
        st.dataframe(report, width="stretch", hide_index=True)
