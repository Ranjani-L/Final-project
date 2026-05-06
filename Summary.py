import streamlit as st
import pandas as pd

st.title("📝 AI Summary")

try:
    df = pd.read_csv("output/comments.csv")

    total_comments = len(df)

    positive = len(df[df["sentiment"] == "positive"])
    negative = len(df[df["sentiment"] == "negative"])
    neutral = len(df[df["sentiment"] == "neutral"])

    top_language = df["language"].value_counts().idxmax()

    st.subheader("📌 Overall Summary")

    st.write(f"""
    - Total comments analyzed: {total_comments}
    - Positive comments: {positive}
    - Negative comments: {negative}
    - Neutral comments: {neutral}
    - Most common language: {top_language}
    """)

    # sentiment conclusion
    if positive > negative:
        st.success(
            "Audience reaction is mostly positive."
        )
    elif negative > positive:
        st.error(
            "Audience reaction is mostly negative."
        )
    else:
        st.info(
            "Audience sentiment is balanced."
        )

except Exception as e:
    st.error(f"Error: {e}")