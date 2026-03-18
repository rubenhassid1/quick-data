# Quick Data — LinkedIn Post Analytics Dashboard

Upload your LinkedIn posts CSV and instantly understand what makes your content go viral.

## Features

- **Auto-detection** of text and engagement columns from any CSV format
- **Topic clustering** using TF-IDF + KMeans to group posts by theme
- **Viral insights** — understand why your top posts worked (hooks, length, hashtags)
- **Interactive charts** with LinkedIn-branded design
- **Export** enriched data with cluster labels

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501 in your browser and upload your CSV.

## Deploy to Streamlit Cloud (free)

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set `app.py` as the main file
5. Click Deploy

## CSV Format

Your CSV should have at least a text column. For full analysis include engagement metrics:

| Content | Impressions | Likes |
|---------|-------------|-------|
| My post text here... | 15000 | 230 |
