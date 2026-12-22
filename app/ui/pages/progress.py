import pandas as pd
import streamlit as st

from app.services.tracking import get_mastery, get_mastery_history
from app.ui.styles import page_header

page_header("📈 My progress", "Mastery per topic, based on your quizzes and exams.")
user = st.session_state["user"]

rows = get_mastery(user["id"])
if not rows:
    st.info("No evaluated exam attempts yet. Evaluate an answer in Exam practice to start tracking mastery.")
    st.stop()

df = pd.DataFrame(rows, columns=["topic", "mastery", "attempts"])

col1, col2, col3 = st.columns(3)
col1.metric("Average mastery", f"{df.mastery.mean() * 100:.0f}%")
col2.metric("Strongest topic", df.loc[df.mastery.idxmax(), "topic"])
col3.metric("Needs work", df.loc[df.mastery.idxmin(), "topic"])

st.subheader("Mastery by topic")
st.bar_chart(df.set_index("topic")["mastery"])
st.dataframe(df, hide_index=True, use_container_width=True)

history = get_mastery_history(user["id"])
if history:
    history_df = pd.DataFrame(history, columns=["topic", "score", "recorded_at"])
    history_df["recorded_at"] = pd.to_datetime(history_df["recorded_at"])
    history_chart = history_df.pivot_table(
        index="recorded_at",
        columns="topic",
        values="score",
        aggfunc="last",
    ).sort_index()
    st.subheader("Mastery history")
    st.line_chart(history_chart)

weakest_topic = df.loc[df.mastery.idxmin(), "topic"]
st.markdown(
    f'<div class="card">💡 <b>Suggested next step:</b> review <b>{weakest_topic}</b>.</div>',
    unsafe_allow_html=True,
)
