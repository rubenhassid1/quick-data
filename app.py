import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from collections import Counter
import re
import numpy as np

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Quick Data · LinkedIn Post Analytics",
    page_icon="📊",
    layout="wide",
)

# ─── LinkedIn-branded CSS ──────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --linkedin-blue: #0A66C2;
    --linkedin-blue-hover: #004182;
    --linkedin-light-bg: #F3F2EF;
    --linkedin-card-bg: #FFFFFF;
    --linkedin-text: #191919;
    --linkedin-text-secondary: #666666;
    --linkedin-green: #057642;
    --linkedin-border: #E0DFDC;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    color: var(--linkedin-text);
}

/* Header */
.main-header {
    background: linear-gradient(135deg, #0A66C2 0%, #004182 100%);
    padding: 2rem 2.5rem;
    border-radius: 12px;
    margin-bottom: 2rem;
    display: flex;
    align-items: center;
    gap: 1rem;
}
.main-header h1 {
    color: white !important;
    font-size: 1.8rem !important;
    font-weight: 700 !important;
    margin: 0 !important;
    padding: 0 !important;
}
.main-header p {
    color: rgba(255,255,255,0.85) !important;
    font-size: 1rem !important;
    margin: 0.25rem 0 0 0 !important;
}
.main-header svg {
    flex-shrink: 0;
}

/* Cards */
.metric-card {
    background: var(--linkedin-card-bg);
    border: 1px solid var(--linkedin-border);
    border-radius: 12px;
    padding: 1.5rem;
    text-align: center;
    box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    transition: box-shadow 0.2s;
}
.metric-card:hover {
    box-shadow: 0 4px 12px rgba(0,0,0,0.12);
}
.metric-card .number {
    font-size: 2.2rem;
    font-weight: 700;
    color: var(--linkedin-blue);
    line-height: 1.1;
}
.metric-card .label {
    font-size: 0.85rem;
    color: var(--linkedin-text-secondary);
    margin-top: 0.4rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

/* Cluster tag */
.cluster-tag {
    display: inline-block;
    background: #E8F0FE;
    color: var(--linkedin-blue);
    padding: 0.3rem 0.8rem;
    border-radius: 20px;
    font-size: 0.8rem;
    font-weight: 600;
    margin: 0.15rem;
}

/* Section headers */
.section-header {
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--linkedin-text);
    margin: 2rem 0 1rem 0;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid var(--linkedin-blue);
    display: inline-block;
}

/* Upload area */
.upload-area {
    background: var(--linkedin-card-bg);
    border: 2px dashed var(--linkedin-border);
    border-radius: 12px;
    padding: 3rem 2rem;
    text-align: center;
    margin: 2rem auto;
    max-width: 600px;
}
.upload-area:hover {
    border-color: var(--linkedin-blue);
}

/* Insight card */
.insight-card {
    background: var(--linkedin-card-bg);
    border: 1px solid var(--linkedin-border);
    border-left: 4px solid var(--linkedin-blue);
    border-radius: 8px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
}
.insight-card .insight-title {
    font-weight: 700;
    font-size: 0.95rem;
    color: var(--linkedin-text);
    margin-bottom: 0.4rem;
}
.insight-card .insight-body {
    font-size: 0.88rem;
    color: var(--linkedin-text-secondary);
    line-height: 1.5;
}

/* Post preview */
.post-preview {
    background: var(--linkedin-card-bg);
    border: 1px solid var(--linkedin-border);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 0.8rem;
    box-shadow: 0 1px 2px rgba(0,0,0,0.06);
}
.post-preview .post-text {
    font-size: 0.88rem;
    color: var(--linkedin-text);
    line-height: 1.55;
    white-space: pre-wrap;
}
.post-preview .post-stats {
    margin-top: 0.8rem;
    padding-top: 0.6rem;
    border-top: 1px solid var(--linkedin-border);
    font-size: 0.78rem;
    color: var(--linkedin-text-secondary);
    display: flex;
    gap: 1.2rem;
}
.post-preview .post-stats span {
    font-weight: 600;
    color: var(--linkedin-text);
}

/* Hide Streamlit branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Dataframe styling */
.stDataFrame {
    border: 1px solid var(--linkedin-border) !important;
    border-radius: 8px !important;
    overflow: hidden;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0;
}
.stTabs [data-baseweb="tab"] {
    font-weight: 600;
    font-size: 0.9rem;
}

/* Button override */
.stButton > button {
    background-color: var(--linkedin-blue) !important;
    color: white !important;
    border: none !important;
    border-radius: 24px !important;
    padding: 0.5rem 1.5rem !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    transition: background 0.2s !important;
}
.stButton > button:hover {
    background-color: var(--linkedin-blue-hover) !important;
}
</style>
""", unsafe_allow_html=True)

# ─── LinkedIn Logo SVG ────────────────────────────────────────────────────────
LINKEDIN_ICON = """<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40" viewBox="0 0 40 40" fill="none">
<rect width="40" height="40" rx="6" fill="white" fill-opacity="0.15"/>
<path d="M13.5 17H16.5V27H13.5V17ZM15 11.5C15.8284 11.5 16.5 12.1716 16.5 13C16.5 13.8284 15.8284 14.5 15 14.5C14.1716 14.5 13.5 13.8284 13.5 13C13.5 12.1716 14.1716 11.5 15 11.5ZM18.5 17H21.5V18.3C21.9 17.6 22.9 16.8 24.5 16.8C27.4 16.8 28 18.7 28 21.2V27H25V21.8C25 20.6 24.8 19.2 23.3 19.2C21.8 19.2 21.5 20.4 21.5 21.7V27H18.5V17Z" fill="white"/>
</svg>"""

# ─── Header ────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="main-header">
    {LINKEDIN_ICON}
    <div>
        <h1>Quick Data</h1>
        <p>Understand what makes your LinkedIn posts go viral</p>
    </div>
</div>
""", unsafe_allow_html=True)


# ─── Helper Functions ──────────────────────────────────────────────────────────

def detect_columns(df):
    """Auto-detect the text and engagement columns from the CSV."""
    text_col = None
    engagement_col = None

    text_keywords = ["content", "text", "post", "body", "message", "description", "commentary"]
    engagement_keywords = ["impressions", "views", "likes", "reactions", "engagement", "reach", "clicks"]

    cols_lower = {c: c.lower().strip() for c in df.columns}

    for col, col_low in cols_lower.items():
        if text_col is None:
            for kw in text_keywords:
                if kw in col_low:
                    text_col = col
                    break

        if engagement_col is None:
            for kw in engagement_keywords:
                if kw in col_low:
                    engagement_col = col
                    break

    # Fallback: longest average string column = text, first numeric = engagement
    if text_col is None:
        str_cols = df.select_dtypes(include=["object"]).columns
        if len(str_cols) > 0:
            avg_lens = {c: df[c].astype(str).str.len().mean() for c in str_cols}
            text_col = max(avg_lens, key=avg_lens.get)

    if engagement_col is None:
        num_cols = df.select_dtypes(include=["number"]).columns.tolist()
        if len(num_cols) > 0:
            engagement_col = num_cols[0]

    return text_col, engagement_col


def clean_text(text):
    """Basic text cleaning for NLP."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()


def extract_hooks(text):
    """Extract the opening line (hook) of a post."""
    if not isinstance(text, str):
        return ""
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    return lines[0] if lines else ""


def get_top_keywords(texts, n=10):
    """Get top TF-IDF keywords from a list of texts."""
    vec = TfidfVectorizer(max_features=200, stop_words="english", ngram_range=(1, 2))
    try:
        tfidf = vec.fit_transform(texts)
        scores = tfidf.mean(axis=0).A1
        top_idx = scores.argsort()[-n:][::-1]
        words = vec.get_feature_names_out()
        return [(words[i], round(scores[i], 4)) for i in top_idx]
    except Exception:
        return []


def cluster_posts(df, text_col, n_clusters=None):
    """Cluster posts by content using TF-IDF + KMeans."""
    texts = df[text_col].apply(clean_text).tolist()
    valid_mask = [len(t) > 10 for t in texts]
    valid_texts = [t for t, v in zip(texts, valid_mask) if v]

    if len(valid_texts) < 4:
        df["Cluster"] = 0
        df["Cluster Label"] = "All Posts"
        return df, {"All Posts": get_top_keywords(valid_texts, 5)}

    vec = TfidfVectorizer(max_features=500, stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = vec.fit_transform(valid_texts)

    if n_clusters is None:
        n_clusters = min(max(2, len(valid_texts) // 8), 8)

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(tfidf_matrix)

    # Map back to dataframe
    cluster_col = []
    idx = 0
    for v in valid_mask:
        if v:
            cluster_col.append(labels[idx])
            idx += 1
        else:
            cluster_col.append(-1)
    df["Cluster"] = cluster_col

    # Name clusters by top keywords
    feature_names = vec.get_feature_names_out()
    cluster_names = {}
    cluster_keywords = {}
    for i in range(n_clusters):
        center = km.cluster_centers_[i]
        top_idx = center.argsort()[-4:][::-1]
        top_words = [feature_names[j] for j in top_idx]
        name = " / ".join(top_words[:3]).title()
        cluster_names[i] = name
        cluster_keywords[name] = [(feature_names[j], round(center[j], 4)) for j in top_idx]

    cluster_names[-1] = "Uncategorized"
    df["Cluster Label"] = df["Cluster"].map(cluster_names)

    # PCA for visualization
    if tfidf_matrix.shape[0] > 2:
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(tfidf_matrix.toarray())
        coord_x, coord_y = [], []
        idx = 0
        for v in valid_mask:
            if v:
                coord_x.append(coords[idx, 0])
                coord_y.append(coords[idx, 1])
                idx += 1
            else:
                coord_x.append(None)
                coord_y.append(None)
        df["_x"] = coord_x
        df["_y"] = coord_y

    return df, cluster_keywords


def generate_insights(df, text_col, eng_col, cluster_keywords):
    """Generate human-readable insights about viral posts."""
    insights = []

    if eng_col and eng_col in df.columns:
        # Top performing cluster
        cluster_perf = df.groupby("Cluster Label")[eng_col].mean().sort_values(ascending=False)
        if len(cluster_perf) > 1:
            best = cluster_perf.index[0]
            worst = cluster_perf.index[-1]
            if best != "Uncategorized":
                ratio = cluster_perf.iloc[0] / max(cluster_perf.iloc[-1], 1)
                insights.append({
                    "title": f"Your best-performing topic: {best}",
                    "body": f"Posts about \"{best}\" get {ratio:.1f}x more engagement than \"{worst}\". Double down on this topic."
                })

        # Post length analysis
        df["_len"] = df[text_col].astype(str).str.len()
        top_25 = df.nlargest(max(1, len(df) // 4), eng_col)
        bottom_25 = df.nsmallest(max(1, len(df) // 4), eng_col)
        avg_top_len = top_25["_len"].mean()
        avg_bottom_len = bottom_25["_len"].mean()
        if avg_top_len > avg_bottom_len * 1.2:
            insights.append({
                "title": "Longer posts perform better",
                "body": f"Your top posts average {int(avg_top_len)} characters vs {int(avg_bottom_len)} for low performers. Don't be afraid to go deep."
            })
        elif avg_bottom_len > avg_top_len * 1.2:
            insights.append({
                "title": "Shorter posts perform better",
                "body": f"Your top posts average {int(avg_top_len)} characters vs {int(avg_bottom_len)} for low performers. Keep it concise."
            })

        # Hook analysis
        df["_hook"] = df[text_col].apply(extract_hooks)
        hook_with_question = df[df["_hook"].str.contains(r"\?", na=False)]
        if len(hook_with_question) >= 3:
            q_eng = hook_with_question[eng_col].mean()
            nq_eng = df[~df.index.isin(hook_with_question.index)][eng_col].mean()
            if q_eng > nq_eng * 1.15:
                insights.append({
                    "title": "Questions in hooks drive engagement",
                    "body": f"Posts opening with a question get {((q_eng/max(nq_eng,1))-1)*100:.0f}% more engagement. Start with a compelling question."
                })

        # Hashtag analysis
        df["_hashtags"] = df[text_col].astype(str).apply(lambda x: len(re.findall(r"#\w+", x)))
        if df["_hashtags"].max() > 0:
            corr = df[["_hashtags", eng_col]].corr().iloc[0, 1]
            if abs(corr) > 0.15:
                direction = "more" if corr > 0 else "fewer"
                insights.append({
                    "title": f"Use {direction} hashtags",
                    "body": f"There's a {'positive' if corr > 0 else 'negative'} correlation ({corr:.2f}) between hashtag count and engagement."
                })

    if not insights:
        insights.append({
            "title": "Upload more data for deeper insights",
            "body": "With more posts and engagement data, Quick Data can uncover patterns in your content performance."
        })

    return insights


# ─── Main App ──────────────────────────────────────────────────────────────────

# Upload area
st.markdown('<div class="upload-area">', unsafe_allow_html=True)
uploaded_file = st.file_uploader(
    "Drop your LinkedIn posts CSV here",
    type=["csv"],
    help="Export your LinkedIn post analytics as CSV and upload it here."
)
st.markdown('</div>', unsafe_allow_html=True)

if uploaded_file is not None:
    # Read CSV
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Could not read the CSV file: {e}")
        st.stop()

    if len(df) < 2:
        st.warning("The CSV needs at least 2 posts to analyze.")
        st.stop()

    text_col, eng_col = detect_columns(df)

    if text_col is None:
        st.error("Could not find a text/content column. Make sure your CSV has a column with post text.")
        st.stop()

    # ─── Sidebar controls ─────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown(f"""
        <div style="padding:1rem 0;">
            {LINKEDIN_ICON}
            <p style="font-weight:700;font-size:1.1rem;margin:0.5rem 0 0 0;color:#0A66C2;">Quick Data</p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("---")
        st.markdown("**Detected Columns**")
        text_col = st.selectbox("Post text column", df.columns.tolist(), index=df.columns.tolist().index(text_col) if text_col in df.columns.tolist() else 0)

        eng_options = ["(none)"] + df.select_dtypes(include=["number"]).columns.tolist()
        eng_default = eng_options.index(eng_col) if eng_col in eng_options else 0
        eng_selection = st.selectbox("Engagement column", eng_options, index=eng_default)
        eng_col = eng_selection if eng_selection != "(none)" else None

        st.markdown("---")
        n_clusters = st.slider("Number of topic clusters", 2, 10, value=min(5, max(2, len(df) // 8)))

        if eng_col:
            try:
                df[eng_col] = pd.to_numeric(df[eng_col], errors="coerce")
            except Exception:
                pass

    # ─── Clustering ────────────────────────────────────────────────────────────
    df, cluster_keywords = cluster_posts(df, text_col, n_clusters)

    # ─── Top Metrics ───────────────────────────────────────────────────────────
    cols = st.columns(4)
    with cols[0]:
        st.markdown(f"""<div class="metric-card">
            <div class="number">{len(df):,}</div>
            <div class="label">Total Posts</div>
        </div>""", unsafe_allow_html=True)
    with cols[1]:
        st.markdown(f"""<div class="metric-card">
            <div class="number">{df['Cluster Label'].nunique()}</div>
            <div class="label">Topics Found</div>
        </div>""", unsafe_allow_html=True)
    with cols[2]:
        if eng_col:
            avg_eng = df[eng_col].mean()
            st.markdown(f"""<div class="metric-card">
                <div class="number">{avg_eng:,.0f}</div>
                <div class="label">Avg {eng_col}</div>
            </div>""", unsafe_allow_html=True)
        else:
            avg_len = df[text_col].astype(str).str.len().mean()
            st.markdown(f"""<div class="metric-card">
                <div class="number">{int(avg_len):,}</div>
                <div class="label">Avg Post Length</div>
            </div>""", unsafe_allow_html=True)
    with cols[3]:
        if eng_col:
            top_eng = df[eng_col].max()
            st.markdown(f"""<div class="metric-card">
                <div class="number">{top_eng:,.0f}</div>
                <div class="label">Best {eng_col}</div>
            </div>""", unsafe_allow_html=True)
        else:
            longest = df[text_col].astype(str).str.len().max()
            st.markdown(f"""<div class="metric-card">
                <div class="number">{int(longest):,}</div>
                <div class="label">Longest Post</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ─── Tabs ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs(["Topic Clusters", "Why They Worked", "Top Posts", "Raw Data"])

    # TAB 1: Clusters
    with tab1:
        st.markdown('<div class="section-header">Topic Clusters</div>', unsafe_allow_html=True)

        if "_x" in df.columns and "_y" in df.columns:
            scatter_df = df.dropna(subset=["_x", "_y"]).copy()
            scatter_df["preview"] = scatter_df[text_col].astype(str).str[:120] + "..."
            fig = px.scatter(
                scatter_df,
                x="_x", y="_y",
                color="Cluster Label",
                hover_data={"preview": True, "_x": False, "_y": False, "Cluster Label": True},
                color_discrete_sequence=["#0A66C2", "#057642", "#B24020", "#915907", "#5E3AA1", "#C37D16", "#A0A0A0", "#DD5143"],
                height=500,
            )
            fig.update_layout(
                plot_bgcolor="white",
                paper_bgcolor="white",
                font=dict(family="Inter, sans-serif"),
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
                legend=dict(
                    title="Topic",
                    bgcolor="rgba(255,255,255,0.9)",
                    bordercolor="#E0DFDC",
                    borderwidth=1,
                    font=dict(size=12),
                ),
                margin=dict(l=20, r=20, t=30, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)

        # Cluster breakdown
        if eng_col:
            cluster_stats = df.groupby("Cluster Label").agg(
                Posts=(text_col, "count"),
                **{f"Avg {eng_col}": (eng_col, "mean")},
                **{f"Max {eng_col}": (eng_col, "max")},
            ).sort_values(f"Avg {eng_col}", ascending=False).reset_index()
        else:
            cluster_stats = df.groupby("Cluster Label").agg(
                Posts=(text_col, "count"),
            ).sort_values("Posts", ascending=False).reset_index()

        # Bar chart
        if eng_col:
            bar_fig = px.bar(
                cluster_stats,
                x="Cluster Label",
                y=f"Avg {eng_col}",
                color="Cluster Label",
                color_discrete_sequence=["#0A66C2", "#057642", "#B24020", "#915907", "#5E3AA1", "#C37D16", "#A0A0A0", "#DD5143"],
                height=350,
            )
            bar_fig.update_layout(
                showlegend=False,
                plot_bgcolor="white",
                paper_bgcolor="white",
                font=dict(family="Inter, sans-serif"),
                xaxis_title="",
                yaxis_title=f"Average {eng_col}",
                margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(bar_fig, use_container_width=True)

        st.dataframe(cluster_stats, use_container_width=True, hide_index=True)

        # Keywords per cluster
        st.markdown('<div class="section-header">Keywords per Topic</div>', unsafe_allow_html=True)
        for name, kws in cluster_keywords.items():
            tags = " ".join([f'<span class="cluster-tag">{w}</span>' for w, _ in kws])
            st.markdown(f"**{name}**<br>{tags}", unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)

    # TAB 2: Insights
    with tab2:
        st.markdown('<div class="section-header">Why Your Posts Worked</div>', unsafe_allow_html=True)
        insights = generate_insights(df, text_col, eng_col, cluster_keywords)
        for ins in insights:
            st.markdown(f"""<div class="insight-card">
                <div class="insight-title">{ins['title']}</div>
                <div class="insight-body">{ins['body']}</div>
            </div>""", unsafe_allow_html=True)

        # Top keywords overall
        st.markdown('<div class="section-header">Your Signature Words</div>', unsafe_allow_html=True)
        all_keywords = get_top_keywords(df[text_col].apply(clean_text).tolist(), 20)
        if all_keywords:
            kw_df = pd.DataFrame(all_keywords, columns=["Keyword", "TF-IDF Score"])
            fig_kw = px.bar(
                kw_df,
                x="TF-IDF Score",
                y="Keyword",
                orientation="h",
                color_discrete_sequence=["#0A66C2"],
                height=max(350, len(kw_df) * 28),
            )
            fig_kw.update_layout(
                plot_bgcolor="white",
                paper_bgcolor="white",
                font=dict(family="Inter, sans-serif"),
                yaxis=dict(autorange="reversed"),
                margin=dict(l=20, r=20, t=10, b=20),
            )
            st.plotly_chart(fig_kw, use_container_width=True)

    # TAB 3: Top Posts
    with tab3:
        st.markdown('<div class="section-header">Top Performing Posts</div>', unsafe_allow_html=True)
        if eng_col:
            top_posts = df.nlargest(10, eng_col)
        else:
            top_posts = df.head(10)

        for _, row in top_posts.iterrows():
            post_text = str(row[text_col])[:500]
            stats_html = ""
            if eng_col:
                stats_html = f'<div class="post-stats"><div>{eng_col}: <span>{row[eng_col]:,.0f}</span></div><div>Cluster: <span>{row["Cluster Label"]}</span></div></div>'
            st.markdown(f"""<div class="post-preview">
                <div class="post-text">{post_text}</div>
                {stats_html}
            </div>""", unsafe_allow_html=True)

    # TAB 4: Raw Data
    with tab4:
        st.markdown('<div class="section-header">All Posts Data</div>', unsafe_allow_html=True)
        display_cols = [c for c in df.columns if not c.startswith("_")]
        st.dataframe(df[display_cols], use_container_width=True, hide_index=True)

        csv = df[display_cols].to_csv(index=False)
        st.download_button(
            "Download enriched CSV",
            csv,
            "quick_data_enriched.csv",
            "text/csv",
        )

else:
    # Empty state
    st.markdown("""
    <div style="text-align:center; padding:2rem 0;">
        <p style="font-size:1.1rem; color:#666;">Upload your LinkedIn post analytics CSV to get started.</p>
        <p style="font-size:0.9rem; color:#999; max-width:500px; margin:1rem auto;">
            Export your posts from LinkedIn Analytics or any scheduling tool.<br>
            Quick Data will automatically detect text and engagement columns.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Sample format
    with st.expander("What should my CSV look like?"):
        st.markdown("""
        Your CSV should have at least a **text/content column** with your post text. For full analysis, include an **engagement column** (impressions, likes, etc.).

        | Content | Impressions | Likes |
        |---------|-------------|-------|
        | My post text here... | 15000 | 230 |
        | Another post... | 8500 | 120 |
        """)
