# Google Play Review Topic Modeler

A Streamlit application that scrapes Google Play reviews, cleans them with NLTK, and compares LDA and LSA topic models.

## Setup

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL shown by Streamlit. The app includes an offline sample dataset and automatically downloads required NLTK resources when first used.

## Usage

1. Choose scraping, CSV upload, or sample data in the sidebar.
2. Configure stopwords and select LDA or LSA.
3. Set the topic count and number of top words.
4. Explore keywords, word clouds, clusters, and tagged reviews across the four dashboard tabs.
