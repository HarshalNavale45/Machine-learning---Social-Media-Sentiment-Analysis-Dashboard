import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os
import time
import requests
from streamlit_lottie import st_lottie
import re
from collections import Counter

# ---- PAGE CONFIG ----
st.set_page_config(
    page_title="Social Sentiment Pro",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---- CUSTOM NEON DARK CSS ----
st.markdown("""
<style>
    /* Ultra Dark Background with Neon Glows */
    .stApp {
        background-color: #050505;
        background-image: 
            radial-gradient(circle at 15% 50%, rgba(0, 255, 135, 0.08), transparent 25%),
            radial-gradient(circle at 85% 30%, rgba(255, 0, 85, 0.08), transparent 25%);
        color: #ffffff;
    }
    
    /* Headers */
    h1, h2, h3 {
        font-family: 'Inter', sans-serif;
        background: -webkit-linear-gradient(#00ff87, #60efff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
    }
    
    /* Beginner Friendly Subheaders */
    h4 {
        color: #ffffff;
        font-weight: 400;
        opacity: 0.9;
    }
    
    /* Glassmorphism Cards with Neon Borders */
    div.css-1r6slb0, div.css-12oz5g7 {
        background: rgba(20, 20, 25, 0.7);
        backdrop-filter: blur(15px);
        -webkit-backdrop-filter: blur(15px);
        border: 1px solid rgba(96, 239, 255, 0.15);
        border-radius: 16px;
        padding: 20px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.5);
    }
    
    /* KPI Metrics Styling */
    div[data-testid="stMetricValue"] {
        font-size: 2.8rem;
        font-weight: 900;
        color: #ffffff !important;
        text-shadow: 0 0 10px rgba(96, 239, 255, 0.5);
    }
    
    div[data-testid="stMetricLabel"] {
        font-size: 1.2rem;
        color: #a0aab2 !important;
        font-weight: 600;
    }
    
    /* Button Animation */
    .stButton>button {
        background: linear-gradient(90deg, #ff0055 0%, #ff00c8 100%);
        border: none;
        color: white;
        padding: 12px 28px;
        border-radius: 50px;
        font-weight: bold;
        letter-spacing: 1px;
        transition: all 0.4s ease;
        box-shadow: 0 4px 15px 0 rgba(255, 0, 85, 0.4);
    }
    
    .stButton>button:hover {
        transform: scale(1.05);
        box-shadow: 0 6px 25px 0 rgba(255, 0, 85, 0.6);
    }
</style>
""", unsafe_allow_html=True)

# ---- COLOR PALETTE ----
# Neon Colors for maximum visual pop
COLOR_MAP = {
    'Positive': '#00ff87',  # Neon Green
    'Neutral': '#60efff',   # Bright Cyan
    'Negative': '#ff0055'   # Neon Pink/Red
}

# ---- LOAD DATA & MODELS ----
@st.cache_data
def load_data():
    try:
        df = pd.read_csv('data/social_media_data.csv')
        df['Date'] = pd.to_datetime(df['Date'])
        return df
    except FileNotFoundError:
        return pd.DataFrame()

@st.cache_resource
def load_models():
    try:
        model = joblib.load('models/sentiment_model.pkl')
        vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
        return model, vectorizer
    except FileNotFoundError:
        return None, None

def load_lottieurl(url: str):
    try:
        r = requests.get(url)
        if r.status_code != 200:
            return None
        return r.json()
    except:
        return None

# Clean Text Function for Live Prediction
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

# ---- MAIN APP ----
df = load_data()
model, vectorizer = load_models()

# Lottie Animations (Adds life to the dashboard)
lottie_social = load_lottieurl("https://assets5.lottiefiles.com/packages/lf20_q5pk6p1k.json")
lottie_predict = load_lottieurl("https://assets1.lottiefiles.com/packages/lf20_5n8qxrgw.json")

# Sidebar
st.sidebar.title("🎛️ App Menu")
page = st.sidebar.radio("Navigate to:", ["📊 Main Dashboard", "🤖 AI Live Test", "ℹ️ How It Works"])

# Only show filters on Dashboard page
if page == "📊 Main Dashboard" and not df.empty:
    st.sidebar.markdown("---")
    st.sidebar.subheader("🔍 Easy Filters")
    st.sidebar.markdown("Use these to slice the data!")
    
    # Platform Filter
    all_platforms = df['Platform'].unique()
    selected_platforms = st.sidebar.multiselect("Choose Platforms:", options=all_platforms, default=all_platforms)
    
    # Sentiment Filter
    all_sentiments = df['Sentiment'].unique()
    selected_sentiments = st.sidebar.multiselect("Choose Sentiments:", options=all_sentiments, default=all_sentiments)
    
    # Engagement Filter
    min_likes = st.sidebar.slider("Show posts with at least X Likes:", min_value=0, max_value=int(df['Likes'].max()), value=0)
    
    # Apply Filters
    filtered_df = df[
        (df['Platform'].isin(selected_platforms)) & 
        (df['Sentiment'].isin(selected_sentiments)) &
        (df['Likes'] >= min_likes)
    ]
else:
    filtered_df = df

if page == "📊 Main Dashboard":
    col1, col2 = st.columns([3, 1])
    with col1:
        st.title("Social Media AI Analyzer")
        st.markdown("#### Instantly understand what the world is saying about your brand.")
    with col2:
        if lottie_social:
            st_lottie(lottie_social, height=120, key="social")
            
    if filtered_df.empty:
        if df.empty:
            st.warning("No data found! Please run the data generator script.")
        else:
            st.warning("No data matches your current filter criteria. Please adjust the sidebar filters.")
    else:
        # ---- KPI Metrics ----
        st.markdown("<br>", unsafe_allow_html=True)
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        
        total_posts = len(filtered_df)
        pos_posts = len(filtered_df[filtered_df['Sentiment'] == 'Positive'])
        pos_pct = round((pos_posts / total_posts) * 100, 1) if total_posts > 0 else 0
        total_likes = filtered_df['Likes'].sum()
        avg_retweets = round(filtered_df['Retweets/Shares'].mean(), 1) if total_posts > 0 else 0
        
        kpi1.metric("📝 Total Comments Read", f"{total_posts:,}")
        kpi2.metric("💚 Happiness Score", f"{pos_pct}%")
        kpi3.metric("🔥 Total Likes", f"{total_likes:,}")
        kpi4.metric("🔄 Avg Shares", f"{avg_retweets}")
        
        st.markdown("---")
        
        # ---- Visualizations Row 1 ----
        chart_col1, chart_col2 = st.columns(2)
        
        with chart_col1:
            st.markdown("### What is the Overall Mood?")
            st.markdown("*A simple breakdown of all positive, negative, and neutral posts.*")
            sentiment_counts = filtered_df['Sentiment'].value_counts().reset_index()
            sentiment_counts.columns = ['Sentiment', 'Count']
            
            fig_donut = px.pie(
                sentiment_counts, 
                values='Count', 
                names='Sentiment', 
                hole=0.7,
                color='Sentiment',
                color_discrete_map=COLOR_MAP
            )
            fig_donut.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="white",
                showlegend=False,
                annotations=[dict(text=f"Total<br>{total_posts}", x=0.5, y=0.5, font_size=24, showarrow=False, font_color="white")]
            )
            fig_donut.update_traces(textposition='outside', textinfo='percent+label', marker=dict(line=dict(color='#050505', width=3)))
            st.plotly_chart(fig_donut, use_container_width=True)
            
        with chart_col2:
            st.markdown("### Where are people posting?")
            st.markdown("*See which platforms have the most happy or angry users.*")
            fig_sunburst = px.sunburst(
                filtered_df, 
                path=['Platform', 'Sentiment'], 
                color='Sentiment',
                color_discrete_map=COLOR_MAP
            )
            fig_sunburst.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="white",
                margin=dict(t=10, l=10, r=10, b=10)
            )
            fig_sunburst.update_traces(marker=dict(line=dict(color='#050505', width=2)))
            st.plotly_chart(fig_sunburst, use_container_width=True)

        # ---- Visualizations Row 1.5 (Radar & Alerts) ----
        st.markdown("---")
        radar_col, alert_col = st.columns(2)
        
        with radar_col:
            st.markdown("### 🎯 Platform Sentiment Profile")
            st.markdown("*A multi-dimensional radar view of positive brand mentions across networks.*")
            
            # Prepare data for Radar Chart
            radar_df = filtered_df[filtered_df['Sentiment'] == 'Positive']['Platform'].value_counts().reset_index()
            radar_df.columns = ['Platform', 'Positive Posts']
            if not radar_df.empty and len(radar_df) >= 3:
                fig_radar = go.Figure()
                fig_radar.add_trace(go.Scatterpolar(
                    r=radar_df['Positive Posts'],
                    theta=radar_df['Platform'],
                    fill='toself',
                    fillcolor='rgba(0, 255, 135, 0.2)',
                    line=dict(color=COLOR_MAP['Positive'], width=3),
                    name='Positive Mentions'
                ))
                fig_radar.update_layout(
                    polar=dict(
                        radialaxis=dict(visible=False, showticklabels=False),
                        angularaxis=dict(tickfont=dict(size=14, color="white")),
                        bgcolor="rgba(0,0,0,0)"
                    ),
                    showlegend=False,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="white",
                    margin=dict(t=40, b=20, l=40, r=40),
                    height=350
                )
                st.plotly_chart(fig_radar, use_container_width=True)
            else:
                st.info("Not enough positive data across different platforms to draw a radar chart.")
                
        with alert_col:
            st.markdown("### ⚠️ PR Crisis Alerts")
            st.markdown("*Highly shared angry posts that require immediate customer support action.*")
            
            critical_df = filtered_df[(filtered_df['Sentiment'] == 'Negative')].sort_values(by='Retweets/Shares', ascending=False).head(3)
            if not critical_df.empty:
                for _, row in critical_df.iterrows():
                    st.markdown(f"""
                    <div style="background: rgba(255, 0, 85, 0.05); border-left: 4px solid {COLOR_MAP['Negative']}; padding: 12px; border-radius: 8px; margin-bottom: 12px; box-shadow: 0 4px 10px rgba(255,0,85,0.1);">
                        <small style="color: {COLOR_MAP['Negative']}; font-weight: 800; letter-spacing: 1px;">{row['Platform'].upper()} • 🔥 {row['Retweets/Shares']} SHARES</small><br>
                        <span style="color: #eeeeee; font-style: italic;">"{row['Text']}"</span>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div style="background: rgba(0, 255, 135, 0.05); border-left: 4px solid {COLOR_MAP['Positive']}; padding: 20px; border-radius: 8px; text-align: center;">
                    <h3 style="color: {COLOR_MAP['Positive']};">All Clear! 🌟</h3>
                    <p style="color: white;">No highly shared negative posts found. Your brand reputation is currently safe.</p>
                </div>
                """, unsafe_allow_html=True)

        # ---- Visualizations Row 2 ----
        st.markdown("---")
        st.markdown("### How has the mood changed over time?")
        st.markdown("*Follow the timeline to spot days where negative or positive comments spiked.*")
        timeline_df = filtered_df.groupby(['Date', 'Sentiment']).size().reset_index(name='Count')
        
        fig_area = px.area(
            timeline_df, 
            x='Date', 
            y='Count', 
            color='Sentiment',
            color_discrete_map=COLOR_MAP,
            line_shape='spline'
        )
        fig_area.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="white",
            xaxis=dict(showgrid=False, title=""),
            yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', title="Number of Posts"),
            hovermode="x unified"
        )
        st.plotly_chart(fig_area, use_container_width=True)
        
        # ---- Visualizations Row 3 (Keyword Analysis) ----
        st.markdown("---")
        st.markdown("### Why are people feeling this way?")
        st.markdown("*The AI automatically finds the most common words used in Positive vs. Negative reviews.*")
        kw_col1, kw_col2 = st.columns(2)
        
        def get_top_keywords(text_series, color):
            text = " ".join(text_series.dropna()).lower()
            stopwords = set(["the", "a", "to", "is", "of", "and", "in", "it", "for", "with", "this", "my", "on", "i", "you", "are", "they", "that", "was"])
            words = [w for w in re.findall(r'\\b[a-z]{4,}\\b', text) if w not in stopwords]
            if not words:
                return None
            
            top_words = Counter(words).most_common(8)
            df_words = pd.DataFrame(top_words, columns=['Word', 'Frequency']).sort_values(by='Frequency', ascending=True)
            
            fig = px.bar(
                df_words, 
                x='Frequency', 
                y='Word', 
                orientation='h',
                color_discrete_sequence=[color],
                text='Word'
            )
            fig.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="white",
                xaxis=dict(showgrid=False, visible=False),
                yaxis=dict(showgrid=False, visible=False),
                height=350,
                margin=dict(l=0, r=0, t=10, b=0),
                showlegend=False
            )
            fig.update_traces(textposition='inside', textfont=dict(size=16, color='black'))
            return fig

        with kw_col1:
            st.markdown(f"<h4 style='text-align: center; color: {COLOR_MAP['Positive']};'>Top Words in Happy Posts</h4>", unsafe_allow_html=True)
            pos_text = filtered_df[filtered_df['Sentiment'] == 'Positive']['Text']
            if not pos_text.empty:
                fig_pos = get_top_keywords(pos_text, COLOR_MAP['Positive'])
                if fig_pos:
                    st.plotly_chart(fig_pos, use_container_width=True)
            else:
                st.info("No positive posts found.")
                
        with kw_col2:
            st.markdown(f"<h4 style='text-align: center; color: {COLOR_MAP['Negative']};'>Top Words in Angry Posts</h4>", unsafe_allow_html=True)
            neg_text = filtered_df[filtered_df['Sentiment'] == 'Negative']['Text']
            if not neg_text.empty:
                fig_neg = get_top_keywords(neg_text, COLOR_MAP['Negative'])
                if fig_neg:
                    st.plotly_chart(fig_neg, use_container_width=True)
            else:
                st.info("No negative posts found.")
                
        # ---- Visualizations Row 4 (Colorful Bubble Chart) ----
        st.markdown("---")
        st.markdown("### Viral Posts Tracker")
        st.markdown("*Each bubble is a post. Bigger bubbles mean more shares. Hover over them to read the text!*")
        
        plot_df = filtered_df.tail(300).copy()
        
        fig_scatter = px.scatter(
            plot_df, 
            x="Date", 
            y="Likes", 
            size="Retweets/Shares",
            color="Sentiment",
            color_discrete_map=COLOR_MAP,
            hover_name="Platform",
            hover_data=["Text"],
            template="plotly_dark"
        )
        fig_scatter.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="white",
            xaxis=dict(showgrid=False, title=""),
            yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', title="Total Likes"),
        )
        fig_scatter.update_traces(marker=dict(line=dict(color='#050505', width=1)))
        st.plotly_chart(fig_scatter, use_container_width=True)

        
        # Data Viewer and Export
        st.markdown("---")
        dl_col1, dl_col2 = st.columns([3, 1])
        with dl_col1:
            with st.expander("🔍 Peek at the Raw Data (Spreadsheet)"):
                st.dataframe(filtered_df.tail(50).style.map(
                    lambda x: f'background-color: {COLOR_MAP["Negative"]}; color: black; font-weight: bold' if x == 'Negative' 
                    else f'background-color: {COLOR_MAP["Positive"]}; color: black; font-weight: bold' if x == 'Positive' 
                    else f'background-color: {COLOR_MAP["Neutral"]}; color: black; font-weight: bold' if x == 'Neutral' else '',
                    subset=['Sentiment']
                ), use_container_width=True)
        with dl_col2:
            st.markdown("<br>", unsafe_allow_html=True)
            csv = filtered_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Data to Excel/CSV",
                data=csv,
                file_name='sentiment_report.csv',
                mime='text/csv',
            )

elif page == "🤖 AI Live Test":
    st.title("Test the AI Model Yourself! 🧠")
    st.markdown("#### Type any sentence below, and the Machine Learning model will guess if it's positive or negative.")
    st.markdown("---")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        user_input = st.text_area("Type a mock tweet or review here:", height=150, placeholder="e.g. I absolutely love the new features! Amazing work.")
        predict_btn = st.button("🔮 Ask the AI")
        
    with col2:
        if predict_btn and user_input:
            if not model or not vectorizer:
                st.error("Model artifacts not found! Please train the model first.")
            else:
                with st.spinner("🤖 The AI is reading your text..."):
                    time.sleep(1.5) # Simulated delay for dramatic effect
                    
                    cleaned = clean_text(user_input)
                    vec = vectorizer.transform([cleaned])
                    pred = model.predict(vec)[0]
                    probs = model.predict_proba(vec)[0]
                    
                    st.markdown("### The AI's Verdict:")
                    
                    # Display the text the user actually typed in a nice blockquote format
                    st.markdown(f"<div style='background-color: rgba(255,255,255,0.05); padding: 20px; border-left: 5px solid {COLOR_MAP[pred]}; border-radius: 10px; margin-bottom: 20px; font-style: italic; font-size: 1.1rem;'>\"{user_input}\"</div>", unsafe_allow_html=True)
                    
                    if pred == 'Positive':
                        st.success(f"**This looks like a {pred} comment!** 🎯")
                        st.balloons()
                    elif pred == 'Negative':
                        st.error(f"**This looks like a {pred} comment!** ⚠️")
                    else:
                        st.info(f"**This looks like a {pred} comment!** 😐")
                        
                    # Confidence Gauge
                    max_prob = max(probs) * 100
                    fig_gauge = go.Figure(go.Indicator(
                        mode = "gauge+number",
                        value = max_prob,
                        title = {'text': "How confident is the AI?", 'font': {'size': 18, 'color': 'white'}},
                        domain = {'x': [0, 1], 'y': [0, 1]},
                        gauge = {
                            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "white"},
                            'bar': {'color': COLOR_MAP[pred]},
                            'bgcolor': "rgba(0,0,0,0)",
                            'borderwidth': 2,
                            'bordercolor': "rgba(255,255,255,0.2)",
                            'steps': [
                                {'range': [0, 50], 'color': "rgba(255,255,255,0.05)"},
                                {'range': [50, 80], 'color': "rgba(255,255,255,0.1)"},
                                {'range': [80, 100], 'color': "rgba(255,255,255,0.2)"}],
                        }
                    ))
                    fig_gauge.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white", height=250, margin=dict(t=40, b=0))
                    st.plotly_chart(fig_gauge, use_container_width=True)

elif page == "ℹ️ How It Works":
    st.title("How Does This AI Work?")
    st.markdown("""
    ### 🎯 Social Media Sentiment Analysis
    This dashboard isn't just a UI—it's powered by a real **Machine Learning brain**. 
    
    Here is what is happening behind the scenes in simple terms:
    
    1. **Data Collection:** We gathered thousands of tweets, reviews, and comments.
    2. **Text Cleaning:** The computer strips away useless symbols, emojis, and punctuation so it can read the pure words.
    3. **Math Translation:** Computers don't understand English, so we use a technique called **TF-IDF** to turn every word into a mathematical number.
    4. **Learning Patterns:** A Machine Learning algorithm called **Logistic Regression** studied these numbers to figure out that words like *"terrible"* usually mean a Negative score, and *"amazing"* means a Positive score.
    5. **Real-time Scoring:** When you interact with this dashboard, the AI uses what it learned to instantly score new posts on the fly!
    """)
    if lottie_predict:
        st_lottie(lottie_predict, height=350)
