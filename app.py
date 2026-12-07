"""Interactive Streamlit dashboard for Google Play review topic modeling."""

from __future__ import annotations

import io
from urllib.parse import parse_qs, urlparse

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import streamlit as st
from google_play_scraper import Sort
from wordcloud import WordCloud

from preprocessor import preprocess_reviews
from scraper import fetch_reviews, load_sample_reviews
from topic_model import fit_topic_model


st.set_page_config(
    page_title="Play Store Review Topic Modeler",
    page_icon=":material/forum:",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def cached_fetch_reviews(
    app_id_or_url: str,
    count: int,
    country: str,
    newest: bool,
) -> pd.DataFrame:
    sort = Sort.NEWEST if newest else Sort.MOST_RELEVANT
    return fetch_reviews(
        app_id_or_url,
        count=count,
        lang="en",
        country=country,
        sort=sort,
    )


@st.cache_data(show_spinner=False)
def cached_preprocess(
    records: tuple[tuple, ...],
    columns: tuple[str, ...],
    custom_stopwords: str,
) -> tuple[pd.DataFrame, dict]:
    frame = pd.DataFrame(records, columns=list(columns))
    return preprocess_reviews(frame, custom_stopwords)


@st.cache_data(show_spinner=False)
def cached_model(
    cleaned_texts: tuple[str, ...],
    model_type: str,
    n_topics: int,
    n_top_words: int,
) -> tuple[pd.DataFrame, pd.DataFrame, list[list[float]]]:
    keywords, assignments, coordinates, _, _ = fit_topic_model(
        list(cleaned_texts),
        model_type=model_type,
        n_topics=n_topics,
        n_top_words=n_top_words,
    )
    return keywords, assignments, coordinates.tolist()


def normalize_uploaded_csv(frame: pd.DataFrame) -> pd.DataFrame:
    """Map common CSV column names into the dashboard schema."""
    rename_map = {
        "reviewId": "review_id",
        "userName": "user_name",
        "score": "rating",
        "at": "date",
        "thumbsUpCount": "thumbs_up",
        "content": "review_text",
        "text": "review_text",
        "review": "review_text",
    }
    frame = frame.rename(columns=rename_map)
    required = ["review_id", "user_name", "rating", "date", "thumbs_up", "review_text"]
    for column in required:
        if column not in frame.columns:
            frame[column] = "" if column in ("review_id", "user_name", "review_text") else 0
    frame["rating"] = pd.to_numeric(frame["rating"], errors="coerce").fillna(0)
    frame["thumbs_up"] = pd.to_numeric(frame["thumbs_up"], errors="coerce").fillna(0)
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["review_text"] = frame["review_text"].fillna("").astype(str)
    return frame[required]


def dataframe_records(frame: pd.DataFrame) -> tuple[tuple, ...]:
    return tuple(tuple(row) for row in frame.to_numpy())


st.sidebar.title("Review Topic Modeler")
data_source = st.sidebar.radio(
    "Data source",
    ["Scrape Google Play Store", "Upload CSV", "Use Sample Dataset"],
)

st.session_state.setdefault("raw_reviews", load_sample_reviews())
if "fetch_requested" not in st.session_state:
    st.session_state.fetch_requested = False

if data_source == "Scrape Google Play Store":
    app_input = st.sidebar.text_input(
        "App ID or Play Store URL",
        value="com.spotify.music",
        help="Example: com.spotify.music or https://play.google.com/store/apps/details?id=com.spotify.music",
    )
    review_count = st.sidebar.slider("Number of reviews", 100, 1500, 300, 50)
    country = st.sidebar.text_input("Country code", value="us", max_chars=2)
    sort_label = st.sidebar.selectbox("Sort", ["Newest", "Most Relevant"])
    if st.sidebar.button("Fetch Reviews", type="primary", use_container_width=True):
        try:
            with st.spinner("Fetching Google Play reviews..."):
                fetched = cached_fetch_reviews(
                    app_input,
                    review_count,
                    country.lower().strip() or "us",
                    sort_label == "Newest",
                )
            if fetched.empty:
                st.sidebar.warning("No reviews were returned. The sample dataset is still available.")
            else:
                st.session_state.raw_reviews = fetched
                st.session_state.fetch_requested = True
                st.sidebar.success(f"Fetched {len(fetched)} reviews.")
        except Exception as exc:
            st.sidebar.error(f"Unable to fetch reviews: {exc}")
            st.sidebar.info("Showing the current dataset instead.")
elif data_source == "Upload CSV":
    uploaded = st.sidebar.file_uploader("Upload review CSV", type=["csv"])
    if uploaded is not None:
        try:
            uploaded_frame = pd.read_csv(uploaded)
            st.session_state.raw_reviews = normalize_uploaded_csv(uploaded_frame)
            st.sidebar.success(f"Loaded {len(uploaded_frame)} rows.")
        except Exception as exc:
            st.sidebar.error(f"Could not read CSV: {exc}")
else:
    if st.sidebar.button("Reload 50 sample reviews"):
        st.session_state.raw_reviews = load_sample_reviews()
    st.sidebar.caption("Offline demo data covers bugs, UX, pricing, support, and delivery.")

st.sidebar.divider()
custom_stopwords = st.sidebar.text_input(
    "Custom stopwords",
    value="app, good, nice, please",
)
model_type = st.sidebar.selectbox(
    "Topic model",
    [
        "LDA (Latent Dirichlet Allocation)",
        "LSA (Latent Semantic Analysis)",
    ],
)
n_topics = st.sidebar.slider("Number of topics", 2, 10, 5)
n_top_words = st.sidebar.slider("Top words per topic", 5, 15, 10)

raw_reviews = st.session_state.raw_reviews.copy()
if "review_text" not in raw_reviews.columns:
    st.error("The active dataset has no review_text column.")
    st.stop()

with st.spinner("Cleaning reviews and fitting topic model..."):
    clean_frame, stats = cached_preprocess(
        dataframe_records(raw_reviews),
        tuple(raw_reviews.columns),
        custom_stopwords,
    )

if clean_frame.empty:
    st.error("No usable text remains after cleaning. Add more text or reduce custom stopwords.")
    st.stop()

try:
    model_key = "LSA" if model_type.startswith("LSA") else "LDA"
    keywords, assignments, coordinate_values = cached_model(
        tuple(clean_frame["cleaned_text"].tolist()),
        model_key,
        n_topics,
        n_top_words,
    )
except ValueError as exc:
    st.error(f"Topic modeling could not run: {exc}")
    st.stop()

tagged = clean_frame.reset_index(drop=True).copy()
tagged = pd.concat([tagged, assignments.reset_index(drop=True)], axis=1)
tagged["review_snippet"] = tagged["review_text"].astype(str).str.replace("\n", " ").str.slice(0, 180)

st.title("Play Store Review Topic Modeler")
st.caption("Scrape, clean, and explore themes across app store reviews.")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Overview & Cleaned Data",
        "Topic Keywords & Word Clouds",
        "Topic Distribution & 2D Clusters",
        "Tagged Reviews Explorer",
    ]
)

with tab1:
    metric_cols = st.columns(4)
    rating = pd.to_numeric(tagged["rating"], errors="coerce").mean()
    metric_cols[0].metric("Total Reviews", f"{stats['retained_count']:,}")
    metric_cols[1].metric("Average Rating", f"{rating:.2f}" if pd.notna(rating) else "N/A")
    metric_cols[2].metric("Vocabulary Size", f"{stats['vocabulary_size']:,}")
    metric_cols[3].metric("Active Model", model_key)

    rating_counts = (
        pd.to_numeric(tagged["rating"], errors="coerce")
        .dropna()
        .astype(int)
        .value_counts()
        .sort_index()
        .rename_axis("Rating")
        .reset_index(name="Review Count")
    )
    rating_fig = px.bar(
        rating_counts,
        x="Rating",
        y="Review Count",
        text="Review Count",
        title="Rating Distribution",
        color="Review Count",
        color_continuous_scale="Blues",
    )
    rating_fig.update_layout(showlegend=False)
    st.plotly_chart(rating_fig, use_container_width=True)

    preview = tagged[
        ["review_id", "user_name", "rating", "date", "review_text", "cleaned_text"]
    ].rename(columns={"review_text": "Raw Text", "cleaned_text": "Cleaned Text"})
    st.dataframe(preview, use_container_width=True, hide_index=True)
    csv_buffer = io.StringIO()
    tagged.to_csv(csv_buffer, index=False)
    st.download_button(
        "Download Cleaned CSV",
        data=csv_buffer.getvalue(),
        file_name="cleaned_tagged_reviews.csv",
        mime="text/csv",
        use_container_width=True,
    )

with tab2:
    topic_labels = keywords["topic_label"].drop_duplicates().tolist()
    if topic_labels:
        selected_topic_label = st.selectbox("Select topic", topic_labels, key="keyword_topic")
        selected_topic = int(selected_topic_label.split()[-1]) - 1
        topic_words = keywords.loc[keywords["topic"] == selected_topic].sort_values("weight")

        bar = px.bar(
            topic_words,
            x="weight",
            y="keyword",
            orientation="h",
            title=f"Top Weighted Terms - {selected_topic_label}",
            text="weight",
            color="weight",
            color_continuous_scale="Viridis",
        )
        bar.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        bar.update_layout(coloraxis_showscale=False)
        st.plotly_chart(bar, use_container_width=True)

        frequency = dict(zip(topic_words["keyword"], topic_words["weight"]))
        if frequency:
            cloud = WordCloud(
                width=900,
                height=420,
                background_color="white",
                colormap="viridis",
                prefer_horizontal=0.9,
            ).generate_from_frequencies(frequency)
            fig, axis = plt.subplots(figsize=(10, 4.5))
            axis.imshow(cloud, interpolation="bilinear")
            axis.axis("off")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

with tab3:
    distribution = (
        tagged["topic_label"]
        .value_counts()
        .rename_axis("Topic")
        .reset_index(name="Review Count")
        .sort_values("Topic")
    )
    dist_fig = px.bar(
        distribution,
        x="Topic",
        y="Review Count",
        text="Review Count",
        title="Dominant Topic Distribution",
        color="Review Count",
        color_continuous_scale="Teal",
    )
    st.plotly_chart(dist_fig, use_container_width=True)

    coordinates = pd.DataFrame(
        coordinate_values,
        columns=["x", "y"],
    )
    scatter_frame = pd.concat(
        [
            tagged[
                ["topic_label", "topic_score", "rating", "review_snippet"]
            ].reset_index(drop=True),
            coordinates,
        ],
        axis=1,
    )
    scatter = px.scatter(
        scatter_frame,
        x="x",
        y="y",
        color="topic_label",
        size="topic_score",
        hover_data={
            "topic_label": True,
            "topic_score": ":.3f",
            "rating": True,
            "review_snippet": True,
            "x": False,
            "y": False,
        },
        title="Review-to-Topic 2D Cluster",
        labels={"x": "PCA Component 1", "y": "PCA Component 2"},
    )
    scatter.update_traces(marker={"line": {"width": 0.5, "color": "white"}})
    st.plotly_chart(scatter, use_container_width=True)

with tab4:
    filter_cols = st.columns(2)
    topic_options = ["All"] + sorted(tagged["topic_label"].unique().tolist())
    selected_topic_filter = filter_cols[0].selectbox(
        "Filter by dominant topic",
        topic_options,
    )
    rating_options = ["All"] + sorted(
        pd.to_numeric(tagged["rating"], errors="coerce").dropna().unique().tolist(),
        reverse=True,
    )
    rating_filter = filter_cols[1].selectbox("Filter by star rating", rating_options)

    filtered = tagged.copy()
    if selected_topic_filter != "All":
        filtered = filtered.loc[filtered["topic_label"] == selected_topic_filter]
    if rating_filter != "All":
        filtered = filtered.loc[
            pd.to_numeric(filtered["rating"], errors="coerce") == float(rating_filter)
        ]

    explorer = filtered[
        ["review_text", "rating", "topic_label", "topic_score"]
    ].rename(
        columns={
            "review_text": "Review",
            "rating": "Rating",
            "topic_label": "Dominant Topic",
            "topic_score": "Confidence",
        }
    )
    st.dataframe(explorer, use_container_width=True, hide_index=True)

    export_buffer = io.StringIO()
    explorer.to_csv(export_buffer, index=False)
    st.download_button(
        "Export Tagged Reviews",
        data=export_buffer.getvalue(),
        file_name="tagged_reviews.csv",
        mime="text/csv",
        use_container_width=True,
    )
