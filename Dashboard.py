import streamlit as st
import pandas as pd
import re
import string
import emoji
import nltk
from nltk.corpus import stopwords
from back import run

# ================= NLTK =================
if "nltk_downloaded" not in st.session_state:
    nltk.download("stopwords")
    st.session_state["nltk_downloaded"] = True

stop_words = set(stopwords.words("english"))
#=====================Page=============
# ================= TITLE =================
st.markdown(
    """
    <h1 style='text-align:center; color:#FF0000;'>
    📊 Multilingual YouTube Sentiment Analysis
    </h1>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <h4 style='text-align:center; color:#4CAF50;'>
    Powered by YouTube API + Hugging Face Transformers
    </h4>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <h5 style='text-align:center; color:#1E88E5;'>
    Final Project by Ranjani L
    </h5>
    """,
    unsafe_allow_html=True
)
# ================= SESSION STATE =================
if "df" not in st.session_state:
    st.session_state.df = None

# ================= PREPROCESSING =================
def preprocess_text(text):

    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+|#\w+", "", text)
    text = emoji.demojize(text, delimiters=(" ", " "))
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r"\d+", "", text)
    text = text.strip()
    text = " ".join([word for word in text.split()
        if word not in stop_words
    ])

    return text
# ================= CACHE FUNCTION =================
@st.cache_data(show_spinner=False)
def run_pipeline(channel_input):

    run(channel_input)
    comments_df = pd.read_csv("output/comments.csv")
    video_summary = pd.read_csv("output/video_summary.csv")
    channel_summary = pd.read_csv("output/channel_summary.csv")
    return comments_df, video_summary, channel_summary

# ================= SIDEBAR =================
st.sidebar.header("⚙ Input Settings")

channel_input = st.sidebar.text_input(
    "Enter YouTube Channel URL / Handle / Name"
)

run_button = st.sidebar.button("🚀 Run Analysis")

# ================= RUN ANALYSIS =================
if run_button and channel_input:

    with st.spinner("Running multilingual sentiment analysis... ⏳"):

        try:
            df, video_summary, channel_summary = run_pipeline(channel_input)

            st.session_state.df = df
            st.session_state.video_summary = video_summary
            st.session_state.channel_summary = channel_summary

            st.success("✅ Analysis Completed Successfully!")

        except Exception as e:
            st.error(f"❌ Error: {e}")
            st.stop()

# ================= DISPLAY RESULTS =================
if st.session_state.df is not None:

    df = st.session_state.df.copy()

    # ================= CLEAN COMMENTS =================
    df["clean_comment"] = df["comment"].astype(str).apply(preprocess_text)

    # ================= OVERVIEW =================
    st.subheader("📌 Project Overview")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Comments", len(df))
    col2.metric(
        "Total Videos",
        df["video_id"].nunique()
    )
    col3.metric(
        "Languages Detected",
        df["language"].nunique()
    )
    col4.metric(
        "Average Score",
        round(df["score"].mean(), 2)
    )

    # ================= DATA PREVIEW =================
    st.subheader("📄 Comments Dataset")

    st.dataframe(
        df.head(100),
        use_container_width=True
    )

    # ================= SENTIMENT DISTRIBUTION =================
    st.subheader("📊 Sentiment Distribution")

    sentiment_counts = df["sentiment"].value_counts()

    st.bar_chart(sentiment_counts)

    # ================= LANGUAGE DISTRIBUTION =================
    st.subheader("🌐 Language Distribution")

    language_counts = df["language"].value_counts()

    st.bar_chart(language_counts)

    # ================= VIDEO-WISE ANALYSIS =================
    st.subheader("🎬 Video-wise Sentiment Analysis")

    video_titles = df["video_title"].unique()

    selected_video = st.selectbox(
        "Select Video",
        video_titles
    )

    filtered_df = df[
        df["video_title"] == selected_video
    ]

    st.write(
        f"### Selected Video: {selected_video}"
    )

    st.bar_chart(
        filtered_df["sentiment"].value_counts()
    )

    st.dataframe(
        filtered_df[[
            "comment",
            "language",
            "sentiment",
            "score"
        ]].head(20),
        use_container_width=True
    )

    # ================= LANGUAGE FILTER =================
    st.subheader("🔍 Filter by Language")

    language_option = st.selectbox(
        "Choose Language",
        ["All"] + sorted(df["language"].unique().tolist())
    )

    if language_option != "All":
        lang_df = df[df["language"] == language_option]
    else:
        lang_df = df

    st.dataframe(
        lang_df[[
            "comment",
            "language",
            "sentiment",
            "score"
        ]].head(50),
        use_container_width=True
    )

    # ================= DOWNLOAD BUTTON =================
    st.subheader("⬇ Download Results")

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download CSV",
        data=csv,
        file_name="youtube_sentiment_analysis.csv",
        mime="text/csv"
    )

else:

    st.info(
        "👉 Result will displayed here"
    )
