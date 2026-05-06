import pandas as pd
import re
from transformers import pipeline
from googleapiclient.discovery import build
from sqlalchemy import create_engine
import config
import nltk
import emoji
import string
from nltk.corpus import stopwords
from functools import lru_cache
import os

nltk.download('stopwords')

youtube = build("youtube","v3",developerKey=config.YOUTUBE_API_KEY)

engine = create_engine("sqlite:///youtube_analysis.db")

stop_words = set(stopwords.words('english'))

def get_channel_id(input_value):

    if "@" in input_value:
        input_value = input_value.split("@")[-1]

    request = youtube.search().list(
        q=input_value,
        part="snippet",
        type="channel",
        maxResults=1
    )

    response = request.execute()

    if not response["items"]:
        raise ValueError("Channel not found.")

    return response["items"][0]["id"]["channelId"]

def get_uploads_playlist(channel_id):

    res = youtube.channels().list(
        part="contentDetails,snippet",
        id=channel_id
    ).execute()

    uploads = res["items"][0]["contentDetails"][
        "relatedPlaylists"
    ]["uploads"]

    channel_name = res["items"][0]["snippet"]["title"]

    return uploads, channel_name

def get_videos(playlist_id):

    videos = []
    request = youtube.playlistItems().list(
        part="snippet",
        playlistId=playlist_id,
        maxResults=10
    )
    response = request.execute()
    for item in response["items"]:
        videos.append({
            "video_id": item["snippet"]["resourceId"]["videoId"],
            "title": item["snippet"]["title"]
        })
    return videos

def get_comments(video_id, limit=20):

    comments = []

    request = youtube.commentThreads().list(
        part="snippet",
        videoId=video_id,
        maxResults=20,
        textFormat="plainText"
    )

    while request:

        response = request.execute()

        for item in response["items"]:

            comments.append(
                item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
            )

            if len(comments) >= limit:
                return comments

        request = youtube.commentThreads().list_next(
            request,
            response
        )

    return comments
#---------language detection functions---------
def contains_tamil(text):
    return bool(re.search(r'[\u0B80-\u0BFF]', text))


def contains_telugu(text):
    return bool(re.search(r'[\u0C00-\u0C7F]', text))


def contains_hindi(text):
    return bool(re.search(r'[\u0900-\u097F]', text))

def classify_language(text):

    text_lower = text.lower()
    words = text_lower.split()

    has_tamil_script = contains_tamil(text)
    has_telugu_script = contains_telugu(text)
    has_hindi_script = contains_hindi(text)

    has_english = bool(re.search(r'[a-zA-Z]', text))

    tamil_words = [
        "semma", "mokka", "vera",
        "machi", "thala", "nalla",
        "romba", "supera", "dei",
        "machan", "ayyoo", "padam"
    ]

    tamil_patterns = [
        "zh", "nga", "lla"
    ]

    telugu_words = [
        "bagundi", "baagundi",
        "ra", "andi", "avunu",
        "inka", "enti", "ledu",
        "emo", "chala", "babu"
    ]

    telugu_patterns = [
        "andi", "raa", "ayya"
    ]

    hindi_words = [
        "yaar", "bhai", "acha",
        "accha", "mast", "kya",
        "nahi", "bahut", "sahi",
        "jaldi", "arre", "wah",
        "kaise", "haan"
    ]

    hindi_patterns = [
        "bh", "kh", "wala", "ji"
    ]
#----------------Match words and patterns----------------
    tamil_match = any(word in words for word in tamil_words)

    tamil_pattern_match = any(
        pattern in text_lower
        for pattern in tamil_patterns
    )

    telugu_match = any(word in words for word in telugu_words)

    telugu_pattern_match = any(
        pattern in text_lower
        for pattern in telugu_patterns
    )

    hindi_match = any(word in words for word in hindi_words)

    hindi_pattern_match = any(
        pattern in text_lower
        for pattern in hindi_patterns
    )

    english_words = [
        "movie", "video", "song",
        "nice", "awesome",
        "good", "bad",
        "excellent", "worst"
    ]

    has_real_english = any(
        word in words for word in english_words
    )
#------TAmil-----------
    if has_tamil_script:
        if has_english:
            return "Mixed"
        return "Tamil"

    if tamil_match or tamil_pattern_match:
        if has_real_english:
            return "Mixed"
        return "Tamil"
#-----Telugu-----------

    if has_telugu_script:
        if has_english:
            return "Mixed"
        return "Telugu"

    if telugu_match or telugu_pattern_match:
        if has_real_english:
            return "Mixed"
        return "Telugu"
#------Hindi-----------
    if has_hindi_script:
        if has_english:
            return "Mixed"
        return "Hindi"

    if hindi_match or hindi_pattern_match:
        if has_real_english:
            return "Mixed"
        return "Hindi"
    
#---------English----------------
    if has_english:
        return "English"
    return "Other"
#========
def preprocess_text(text):

    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+|#\w+", "", text)
    text = emoji.demojize(text,delimiters=(" ", " "))
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r"\d+", "", text)
    text = text.strip()
    text = " ".join([word for word in text.split()
        if word not in stop_words
    ])
    return text
#--------load models----------------

@lru_cache()
def load_models():

    eng_model = pipeline(
        "sentiment-analysis",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    )

    multi_model = pipeline(
        "text-classification",
        model="cardiffnlp/twitter-xlm-roberta-base-sentiment"
    )

    tel_model = pipeline(
        "text-classification",
        model="gajula21/youtube-sentiment-model-telugu"
    )

    return eng_model, multi_model, tel_model
#---------normalize labels----------------
def normalize_label(label):

    label = label.lower()
    if "positive" in label or label == "label_2":
        return "positive"
    elif "negative" in label or label == "label_0":
        return "negative"
    elif "neutral" in label or label == "label_1":
        return "neutral"
    return "neutral"
#---------get sentiment----------------
def get_sentiment(text, lang):

    if not text.strip():
        return {
            "label": "neutral",
            "score": 0.0
        }

    text = text[:512]

    eng_model, multi_model, tel_model = load_models()

    # ---------- English ----------
    if lang == "English":

        result = eng_model(text)[0]

    # ---------- Telugu ----------
    elif lang == "Telugu":

        result = tel_model(text)[0]

    # ---------- Tamil / Hindi / Mixed ----------
    elif lang in ["Tamil", "Hindi", "Mixed"]:

        result = multi_model(text)[0]

    else:

        return {
            "label": "neutral",
            "score": 0.0
        }

    clean_label = normalize_label(result["label"])

    return {
        "label": clean_label,
        "score": result["score"]
    }
#----------------------------------------
def run(channel_input):

    channel_id = get_channel_id(channel_input)
    playlist_id, channel_name = get_uploads_playlist(channel_id)
    videos = get_videos(playlist_id)
    all_data = []

    for video in videos:
        comments = get_comments(video["video_id"])
        for comment in comments:
            try:
                clean_text = preprocess_text(comment)
                lang = classify_language(comment)
                sent = get_sentiment(clean_text, lang)

                all_data.append({
                    "channel_id": channel_id,
                    "channel_name": channel_name,
                    "video_id": video["video_id"],
                    "video_title": video["title"],
                    "comment": comment,
                    "language": lang,
                    "sentiment": sent["label"],
                    "score": sent["score"]
                })

            except Exception as e:
                print("Error:", e)
                continue
#----------------Create DataFrame----------------
    df = pd.DataFrame(all_data)
    os.makedirs("output", exist_ok=True) # Ensure output directory exists
    df["comment_id"] = range(1, len(df) + 1) # Add comment_id column
    channel_df = pd.DataFrame([{
        "channel_id": channel_id,
        "channel_name": channel_name
    }])

    videos_df = df[
        ["video_id", "video_title"]
    ].drop_duplicates()
    videos_df["channel_id"] = channel_id

    comments_df = df[
        ["comment_id", "video_id", "comment"]
    ]

    sentiment_df = df[
        ["comment_id", "sentiment", "score"]
    ]
#----------------Store in SQLite----------------
    channel_df.to_sql(
        "channel",
        engine,
        if_exists="replace",
        index=False
    )

    videos_df.to_sql(
        "videos",
        engine,
        if_exists="replace",
        index=False
    )

    comments_df.to_sql(
        "comments",
        engine,
        if_exists="replace",
        index=False
    )

    sentiment_df.to_sql(
        "sentiment_results",
        engine,
        if_exists="replace",
        index=False
    )

    df["sentiment"] = df["sentiment"].str.lower()

    video_summary = (
        df.groupby(
            ["video_title", "sentiment"]
        )
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    channel_summary = (
        df["sentiment"]
        .value_counts()
        .reset_index()
    )

    channel_summary.columns = [
        "sentiment",
        "count"
    ]

    df.to_csv(
        "output/comments.csv",
        index=False
    )

    video_summary.to_csv(
        "output/video_summary.csv",
        index=False
    )

    channel_summary.to_csv(
        "output/channel_summary.csv",
        index=False
    )

    print("✅ Project Completed Successfully!")

if __name__ == "__main__":

    channel_input = input(
        "Enter Channel URL / Handle / Name: "
    )
    run(channel_input)