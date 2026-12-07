

```markdown
# Google Play Store Review Topic Modeler

An interactive Streamlit application for extracting, cleaning, and analyzing customer feedback from Google Play Store reviews. The application supports live review scraping, CSV uploads, and an offline sample dataset, pairing NLTK text preprocessing with **Latent Dirichlet Allocation (LDA)** and **Latent Semantic Analysis (LSA)** to surface recurring themes, keywords, word clouds, clusters, and topic-tagged reviews.

---

## Key Features

- **Flexible Data Ingestion**: Scrape reviews from Google Play, upload a custom CSV dataset, or test immediately using the built-in offline sample dataset via the sidebar.
- **Automated NLTK Text Preprocessing**: Cleans raw review text and handles configurable stopword filtering, automatically downloading required NLTK assets on first use.
- **Comparative Topic Modeling**: Switch between **LDA** (probabilistic topic discovery) and **LSA** (semantic dimensionality reduction) to compare extracted themes.
- **Customizable Model Parameters**: Configure stopword settings, topic count, and top-word count dynamically from the UI.
- **Multi-Tab Analytical Dashboard**: Explore top keywords, word clouds, clusters, and tagged reviews across four structured dashboard tabs.

---

## Project Structure

```text
GooglePlayStoreReviewScraper/
├── app.py              # Streamlit dashboard entry point, sidebar controls, and 4-tab UI
├── scraper.py          # Google Play Store review collection logic
├── preprocessor.py     # Text normalization, tokenization, stopword removal, and NLTK setup
├── topic_model.py      # LDA and LSA topic modeling and keyword/cluster extraction
├── requirements.txt    # Python package dependencies
├── .gitignore          # Ignored files and local artifacts
└── README.md           # Project documentation

```

---

## Architecture & Workflow

1. **Data Collection (`scraper.py`)**: Retrieves app review records or loads user-supplied CSV / bundled offline sample reviews.
2. **Text Preprocessing (`preprocessor.py`)**: Normalizes text and filters stopwords using NLTK resources (auto-downloaded on initial run if missing).
3. **Topic Modeling (`topic_model.py`)**: Fits either an **LDA** or **LSA** model using the selected number of topics and extracts top terms and topic assignments.
4. **Interactive Visualization (`app.py`)**: Renders a four-tab dashboard displaying keywords, word clouds, clusters, and topic-tagged reviews.

---

## Installation & Setup

### Prerequisites

* Python **3.9+**
* `pip` and a virtual environment (recommended)

### Steps

1. **Clone the repository**:
```bash
git clone [https://github.com/SANJAYKANNAN002/GooglePlayStoreReviewScraper.git](https://github.com/SANJAYKANNAN002/GooglePlayStoreReviewScraper.git)
cd GooglePlayStoreReviewScraper

```


2. **Create and activate a virtual environment** (optional but recommended):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1

```


3. **Install dependencies**:
```powershell
python -m pip install -r requirements.txt

```


4. **Run the Streamlit application**:
```powershell
streamlit run app.py

```


5. **Open the app**: Navigate to the local URL printed in your terminal (typically `http://localhost:8501`). Required NLTK resources download automatically on first use, and you can run offline immediately using the sample dataset.

---

## Usage Guide

1. **Select a Data Source**: In the left sidebar, choose between live scraping, uploading a CSV file, or using the offline sample dataset.
2. **Configure Preprocessing & Model**: Adjust stopword options and select either **LDA** or **LSA**.
3. **Tune Granularity**: Set the desired number of topics and how many top words to display per topic.
4. **Inspect Results**: Navigate through the four dashboard tabs to examine:
* **Keywords**: Top terms characterizing each topic.
* **Word Clouds**: Visual term prominence across topics.
* **Clusters**: Grouping and structure of review topics.
* **Tagged Reviews**: Individual reviews mapped to their dominant topics.



---

## Configuration & Extensibility

* **Custom Stopwords & Domain Terms**: Extend or customize stopword lists in `preprocessor.py` (or via sidebar controls) to strip app-specific noise words (such as generic app names or filler terms) that obscure actionable feedback.
* **Model Tuning**: Experiment with topic counts and compare LDA vs. LSA outputs across noisy vs. curated review sets to balance interpretability and theme coverage.
* **CSV Input Format**: When uploading a CSV file, ensure the review text column matches the expected schema configured in `app.py` / `preprocessor.py`.

---

## Troubleshooting

* **First-Run NLTK Download Delays**: On the first run requiring NLTK tokenization or stopword corpora, allow a brief moment for automatic resource downloads to complete. Ensure internet access is available if not relying solely on cached/offline paths.
* **Scraping Rate Limits or Missing App IDs**: Verify that the target app identifier is valid and avoid overly aggressive scraping requests in quick succession.
* **Empty or Over-Filtered Text**: If topics return sparse keywords, review stopword settings and check that input reviews contain sufficient non-stopword tokens after cleaning.

---

## Roadmap & Future Enhancements

* [ ] Add sentiment polarity and star-rating breakdowns alongside topic distributions.
* [ ] Support exporting topic summaries and tagged review datasets as CSV/JSON.
* [ ] Add coherence/topic-quality diagnostics to assist with selecting optimal topic counts.
* [ ] Include unit tests for `scraper.py`, `preprocessor.py`, and `topic_model.py`.

---

## Contributing

Contributions, bug reports, and feature enhancements are welcome:

1. Fork the repository.
2. Create a feature branch (`git checkout -b feature/your-enhancement`).
3. Commit your changes (`git commit -m "Add your enhancement"`).
4. Push to the branch (`git push origin feature/your-enhancement`).
5. Open a Pull Request.

---

## License

Specify your project license here (for example, **MIT License**), or add a `LICENSE` file to the repository root.

```

<ElicitationsGroup message="Would you like to refine this further for your repository?">
  <Elicitation label="Tailor README using exact code from the repo files" query="Inspect app.py, scraper.py, preprocessor.py, topic_model.py, and requirements.txt in GooglePlayStoreReviewScraper and tailor the README with exact functions, arguments, and dependencies."/>
  <Elicitation label="Add an MIT License and badges to the README" query="Add a clean MIT License section and status badges to the GooglePlayStoreReviewScraper README."/>
</ElicitationsGroup>

```
