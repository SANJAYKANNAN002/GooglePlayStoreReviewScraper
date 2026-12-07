"""Google Play review scraping and offline sample data."""

from __future__ import annotations

from pathlib import Path
from typing import Literal
from urllib.parse import parse_qs, urlparse

import pandas as pd
from google_play_scraper import Sort, reviews


REVIEW_COLUMNS = [
    "review_id",
    "user_name",
    "rating",
    "date",
    "thumbs_up",
    "review_text",
]


def extract_app_id(app_id_or_url: str) -> str:
    """Extract an app package ID from a package string or Google Play URL."""
    value = app_id_or_url.strip()
    if "://" in value or value.startswith("play.google.com"):
        parsed = urlparse(value if "://" in value else f"https://{value}")
        app_id = parse_qs(parsed.query).get("id", [None])[0]
        if app_id:
            return app_id
    return value


def fetch_reviews(
    app_id: str,
    count: int = 300,
    lang: str = "en",
    country: str = "in",
    sort: Sort = Sort.NEWEST,
    save_path: str | Path = "data/reviews.csv",
) -> pd.DataFrame:
    """Fetch reviews and save them to CSV."""
    app_id = extract_app_id(app_id)
    count = max(1, min(int(count), 2000))
    result, _ = reviews(
        app_id,
        lang=lang,
        country=country,
        sort=sort,
        count=count,
    )
    frame = pd.DataFrame(result)
    if frame.empty:
        frame = pd.DataFrame(columns=REVIEW_COLUMNS)
    else:
        frame = frame.rename(
            columns={
                "reviewId": "review_id",
                "userName": "user_name",
                "score": "rating",
                "at": "date",
                "thumbsUpCount": "thumbs_up",
                "content": "review_text",
            }
        )
        frame = frame.reindex(columns=REVIEW_COLUMNS)
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        frame["rating"] = pd.to_numeric(frame["rating"], errors="coerce")
        frame["thumbs_up"] = pd.to_numeric(frame["thumbs_up"], errors="coerce").fillna(0).astype(int)
        frame["review_text"] = frame["review_text"].fillna("").astype(str)

    output = Path(save_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return frame


def load_sample_reviews() -> pd.DataFrame:
    """Return 50 realistic varied app reviews for offline demonstrations."""
    data = [
        ("s001", "Ava", 2, "Delivery took too long and the order arrived cold.", "bugs"),
        ("s002", "Rohan", 5, "Smooth navigation and a very clean interface.", "ux"),
        ("s003", "Mia", 1, "The app crashes every time I open my account.", "bugs"),
        ("s004", "Leo", 3, "The subscription is expensive compared to other apps.", "pricing"),
        ("s005", "Sara", 4, "Fast checkout and clear payment options.", "performance"),
        ("s006", "Dev", 2, "Customer support did not respond for two days.", "support"),
        ("s007", "Nina", 5, "Excellent music streaming with no buffering.", "performance"),
        ("s008", "Ishan", 1, "Payment is deducted but my subscription is missing.", "pricing"),
        ("s009", "Ella", 3, "Notifications are useful but sometimes arrive very late.", "bugs"),
        ("s010", "Sam", 4, "The dark mode looks beautiful and is easy to use.", "ux"),
        ("s011", "Priya", 2, "Search results are inaccurate and filters do not work.", "bugs"),
        ("s012", "Ben", 5, "Driver arrived quickly and the map tracking is accurate.", "delivery"),
        ("s013", "Neha", 1, "Unable to log in after the latest update.", "bugs"),
        ("s014", "Tom", 3, "Ads appear too often in the free plan.", "pricing"),
        ("s015", "Anya", 4, "The app is lightweight and opens in seconds.", "performance"),
        ("s016", "Kabir", 2, "Customer care gave generic replies and no solution.", "support"),
        ("s017", "Zoe", 5, "Love the personalized recommendations and playlists.", "ux"),
        ("s018", "Max", 1, "The checkout freezes and I lose my cart.", "bugs"),
        ("s019", "Kavya", 3, "Monthly billing changed without a clear explanation.", "pricing"),
        ("s020", "Arjun", 4, "Reliable delivery but the estimated time is often optimistic.", "delivery"),
        ("s021", "Lily", 2, "The latest update made the settings menu confusing.", "ux"),
        ("s022", "Omar", 5, "Great audio quality and minimal interruptions.", "performance"),
        ("s023", "Tara", 1, "App freezes after accepting a call from support.", "bugs"),
        ("s024", "Jack", 4, "Refund was processed quickly after I reported a wrong item.", "support"),
        ("s025", "Meera", 2, "Too many popups requesting premium membership.", "pricing"),
        ("s026", "Chen", 5, "Simple interface and very fast search.", "ux"),
        ("s027", "Raj", 3, "Delivery is fine but restaurant tracking needs improvement.", "delivery"),
        ("s028", "Emma", 1, "The app loses all data during startup.", "bugs"),
        ("s029", "Vikram", 4, "The ride cancellation fee is clearly explained now.", "pricing"),
        ("s030", "Grace", 5, "Offline downloads work perfectly on low storage.", "performance"),
        ("s031", "Noah", 2, "Support ticket was closed before the issue was fixed.", "support"),
        ("s032", "Ivy", 4, "The new bottom menu is easy to reach and organized.", "ux"),
        ("s033", "Yash", 1, "The screen goes blank whenever I upload a picture.", "bugs"),
        ("s034", "Alice", 3, "Food arrives hot when delivery is available, but delays are common.", "delivery"),
        ("s035", "Aria", 5, "Subscription value is excellent for daily use.", "pricing"),
        ("s036", "Finn", 2, "Battery drains rapidly while live location is active.", "performance"),
        ("s037", "Riya", 4, "The chat agent understood my refund problem immediately.", "support"),
        ("s038", "Ethan", 1, "Cannot add an address without the app crashing.", "bugs"),
        ("s039", "Sofia", 3, "Font size is readable, but the layout feels crowded.", "ux"),
        ("s040", "Dhruv", 5, "Fast pickups and accurate estimated arrival times.", "delivery"),
        ("s041", "Maya", 2, "Premium renewal happened before the trial ended.", "pricing"),
        ("s042", "Lucas", 4, "Video playback resumes correctly after interruptions.", "performance"),
        ("s043", "Pooja", 1, "No one from support responded to my cancellation request.", "support"),
        ("s044", "Mason", 3, "The app works, although occasional loading spinners are annoying.", "performance"),
        ("s045", "Amir", 5, "Saved addresses and recent orders make reordering easy.", "ux"),
        ("s046", "Hana", 2, "Order status did not update until I refreshed repeatedly.", "delivery"),
        ("s047", "Cole", 1, "The app says server unavailable every evening.", "bugs"),
        ("s048", "Sia", 4, "The family plan is reasonably priced and easy to manage.", "pricing"),
        ("s049", "Theo", 5, "Maps, menus, and search are polished and responsive.", "ux"),
        ("s050", "Ira", 3, "A useful app, but battery usage and customer support could improve.", "support"),
    ]
    frame = pd.DataFrame(
        data,
        columns=["review_id", "user_name", "rating", "review_text", "_category"],
    )
    frame["date"] = pd.Timestamp("2025-01-01") + pd.to_timedelta(
        range(len(frame)), unit="D"
    )
    frame["thumbs_up"] = (frame["rating"] * 3).astype(int)
    frame = frame.drop(columns="_category")
    return frame.reindex(columns=REVIEW_COLUMNS)
