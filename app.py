
from pathlib import Path
import sys

import pandas as pd
import streamlit as st
import spacy
from textblob import TextBlob
from collections import Counter

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from src.priority import detect_issue, predict_priority
from src.summarizer import summarize_text

st.set_page_config(
    page_title="VoiceIQ",
    page_icon="📊",
    layout="wide"
)

@st.cache_resource
def load_spacy():
    return spacy.load("en_core_web_sm")

nlp = load_spacy()

st.title("VoiceIQ")
st.subheader("Customer Voice Intelligence & Complaint Resolution")
st.caption("NLP-powered customer review and complaint analysis")

tab1, tab2, tab3 = st.tabs([
    "Complaint Analyzer",
    "Dataset Analytics",
    "NLP Insights"
])

# ----------------------------------
# TAB 1: COMPLAINT ANALYZER
# ----------------------------------

with tab1:
    st.header("Analyze a Customer Complaint")

    complaint = st.text_area(
        "Enter customer complaint:",
        height=160,
        placeholder="My laptop arrived damaged and support did not respond..."
    )

    if st.button("Analyze Complaint", type="primary"):

        if not complaint.strip():
            st.warning("Please enter a complaint.")

        else:
            analysis = TextBlob(complaint)
            polarity = analysis.sentiment.polarity
            subjectivity = analysis.sentiment.subjectivity

            if polarity > 0.1:
                sentiment = "Positive"
            elif polarity < -0.1:
                sentiment = "Negative"
            else:
                sentiment = "Neutral"

            issues = detect_issue(complaint)
            priority = predict_priority(complaint)
            summary = summarize_text(complaint)

            doc = nlp(complaint)

            col1, col2, col3 = st.columns(3)

            col1.metric("Sentiment", sentiment)
            col2.metric("Subjectivity", f"{subjectivity:.2f}")
            col3.metric("Priority", priority)

            st.subheader("Detected Issues")
            st.write(", ".join(issues))

            st.subheader("Complaint Summary")
            st.info(summary)

            st.subheader("Named Entities")
            entities = [
                {
                    "Entity": ent.text,
                    "Type": ent.label_
                }
                for ent in doc.ents
            ]

            if entities:
                st.dataframe(
                    pd.DataFrame(entities),
                    use_container_width=True
                )
            else:
                st.write("No named entities detected.")

            st.subheader("POS Tagging")

            pos_data = [
                {
                    "Word": token.text,
                    "POS": token.pos_,
                    "Lemma": token.lemma_,
                    "Morphology": str(token.morph)
                }
                for token in doc
                if not token.is_space
            ]

            st.dataframe(
                pd.DataFrame(pos_data),
                use_container_width=True
            )

            st.subheader("Noun Phrase Chunking")
            st.write([chunk.text for chunk in doc.noun_chunks])

# ----------------------------------
# TAB 2: DATASET ANALYTICS
# ----------------------------------

with tab2:
    st.header("Customer Review Analytics")

    data_file = BASE / "outputs/sentiment_results.csv"

    if data_file.exists():
        df = pd.read_csv(data_file)

        st.metric("Total Reviews", len(df))

        if "sentiment" in df.columns:
            st.subheader("Sentiment Distribution")
            st.bar_chart(df["sentiment"].value_counts())

        if "subjectivity" in df.columns:
            st.subheader("Average Subjectivity")
            st.metric(
                "Subjectivity",
                f"{df['subjectivity'].mean():.2f}"
            )

        if "review_text" in df.columns:
            st.subheader("Sample Reviews")
            st.dataframe(
                df[["review_text", "sentiment"]].head(20),
                use_container_width=True
            )
    else:
        st.warning("Run src/sentiment.py first.")

# ----------------------------------
# TAB 3: NLP INSIGHTS
# ----------------------------------

with tab3:
    st.header("Text Mining and NLP Insights")

    wordcloud = BASE / "outputs/wordcloud.png"
    frequency = BASE / "outputs/word_frequency.png"

    if wordcloud.exists():
        st.subheader("Customer Review Word Cloud")
        st.image(str(wordcloud), use_container_width=True)

    if frequency.exists():
        st.subheader("Top Frequent Words")
        st.image(str(frequency), use_container_width=True)

    bigrams = BASE / "outputs/bigrams.csv"
    trigrams = BASE / "outputs/trigrams.csv"

    if bigrams.exists():
        st.subheader("Most Frequent Bigrams")
        st.dataframe(pd.read_csv(bigrams))

    if trigrams.exists():
        st.subheader("Most Frequent Trigrams")
        st.dataframe(pd.read_csv(trigrams))

st.divider()
st.caption("VoiceIQ | NLP Customer Intelligence Platform")
