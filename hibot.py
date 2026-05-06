import streamlit as st
import pandas as pd

st.title("🤖 YouTube Analysis Chatbot")

try:
    df = pd.read_csv("output/comments.csv")

    # ================= SESSION =================
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # ================= CHAT HISTORY =================
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    # ================= USER INPUT =================
    user_input = st.chat_input(
        "Ask something about the analysis..."
    )

    if user_input:

        st.session_state.messages.append({
            "role": "user",
            "content": user_input
        })

        with st.chat_message("user"):
            st.write(user_input)

        question = user_input.lower()

        # ================= BASIC COUNTS =================

        total_comments = len(df)

        positive_count = len(
            df[df["sentiment"] == "positive"]
        )

        negative_count = len(
            df[df["sentiment"] == "negative"]
        )

        neutral_count = len(
            df[df["sentiment"] == "neutral"]
        )

        total_videos = df["video_title"].nunique()

        total_languages = df["language"].nunique()

        # ================= RESPONSE LOGIC =================

        # Positive comments
        if "positive" in question:

            percent = round(
                (positive_count / total_comments) * 100,
                2
            )

            response = f"""
            ✅ Positive Comments: {positive_count}

            📊 Percentage: {percent}%
            """

        # Negative comments
        elif "negative" in question:

            percent = round(
                (negative_count / total_comments) * 100,
                2
            )

            response = f"""
            ❌ Negative Comments: {negative_count}

            📊 Percentage: {percent}%
            """

        # Neutral comments
        elif "neutral" in question:

            percent = round(
                (neutral_count / total_comments) * 100,
                2
            )

            response = f"""
            😐 Neutral Comments: {neutral_count}

            📊 Percentage: {percent}%
            """

        # Languages
        elif "language" in question:

            lang_counts = (
                df["language"]
                .value_counts()
                .head(10)
            )

            response = f"""
            🌐 Languages Detected: {total_languages}

            Top Languages:

            {lang_counts.to_string()}
            """

        # Top video
        elif "top video" in question or "most discussed" in question:

            top_video = (
                df.groupby("video_title")
                .size()
                .sort_values(ascending=False)
                .index[0]
            )

            response = f"""
            🎬 Most Discussed Video:

            {top_video}
            """

        # Total comments
        elif "total comments" in question:

            response = f"""
            💬 Total Comments Analyzed:
            {total_comments}
            """

        # Total videos
        elif "total videos" in question:

            response = f"""
            🎥 Total Videos:
            {total_videos}
            """

        # Average score
        elif "average score" in question:

            avg_score = round(
                df["score"].mean(),
                3
            )

            response = f"""
            ⭐ Average Sentiment Score:
            {avg_score}
            """

        # Most positive video
        elif "most positive video" in question:

            positive_video = (
                df[df["sentiment"] == "positive"]
                .groupby("video_title")
                .size()
                .sort_values(ascending=False)
                .index[0]
            )

            response = f"""
            😊 Most Positive Video:

            {positive_video}
            """

        # Most negative video
        elif "most negative video" in question:

            negative_video = (
                df[df["sentiment"] == "negative"]
                .groupby("video_title")
                .size()
                .sort_values(ascending=False)
                .index[0]
            )

            response = f"""
            😡 Most Negative Video:

            {negative_video}
            """

        # Best comment
        elif "best comment" in question:

            best_comment = df.sort_values(
                by="score",
                ascending=False
            ).iloc[0]["comment"]

            response = f"""
            🏆 Most Positive Comment:

            {best_comment}
            """

        # Worst comment
        elif "worst comment" in question:

            worst_comment = df.sort_values(
                by="score",
                ascending=True
            ).iloc[0]["comment"]

            response = f"""
            ⚠ Most Negative Comment:

            {worst_comment}
            """

        # Search keyword
        elif "keyword" in question or "search" in question:

            words = question.split()

            if len(words) > 1:

                keyword = words[-1]

                matched = df[
                    df["comment"]
                    .astype(str)
                    .str.contains(
                        keyword,
                        case=False,
                        na=False
                    )
                ]

                response = f"""
                🔍 Comments containing '{keyword}':

                Found: {len(matched)} comments
                """

            else:

                response = """
                Please provide a keyword.
                """

        # Overall summary
        elif "summary" in question or "overview" in question:

            response = f"""
            📌 Channel Summary

            • Total Comments: {total_comments}
            • Total Videos: {total_videos}
            • Languages: {total_languages}

            😊 Positive: {positive_count}
            😐 Neutral: {neutral_count}
            ❌ Negative: {negative_count}

            ⭐ Average Score:
            {round(df['score'].mean(),2)}

            """

        # Help section
        else:

            response = """
            🤖 I can answer questions like:

            • total comments
            • total videos
            • positive comments
            • negative comments
            • neutral comments
            • languages detected
            • top video
            • most positive video
            • most negative video
            • average score
            • best comment
            • worst comment
            • summary
            • search keyword love
            """

        # ================= SAVE RESPONSE =================

        st.session_state.messages.append({
            "role": "assistant",
            "content": response
        })

        with st.chat_message("assistant"):
            st.write(response)

except Exception as e:
    st.error(f"Error: {e}")