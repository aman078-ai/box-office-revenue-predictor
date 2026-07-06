import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import json
from datetime import datetime

# Set page configuration
st.set_page_config(
    page_title="Cinematic Revenue Predictor",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for rich dark themes and glassmorphism styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Inter:wght@300;400;600&display=swap');
    
    /* Core Background and Text Color overrides */
    .stApp {
        background-color: #0b0c10;
        color: #e5e5e7;
        font-family: 'Inter', sans-serif;
    }
    
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif !important;
        letter-spacing: -0.5px;
    }
    
    /* Premium Header Container */
    .header-container {
        background: linear-gradient(135deg, rgba(31, 40, 51, 0.7) 0%, rgba(11, 12, 16, 0.9) 100%);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(102, 252, 241, 0.25);
        border-radius: 20px;
        padding: 2.5rem;
        text-align: center;
        margin-bottom: 2.5rem;
        box-shadow: 0 10px 40px 0 rgba(102, 252, 241, 0.08);
    }
    
    .header-title {
        background: linear-gradient(90deg, #66fcf1 0%, #45a29e 50%, #bd93f9 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3.2rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
    }
    
    .header-subtitle {
        color: #c5c6c7;
        font-size: 1.2rem;
        font-weight: 300;
    }
    
    /* Prediction Glowing Card */
    .pred-card {
        background: linear-gradient(135deg, rgba(31, 40, 51, 0.6) 0%, rgba(11, 12, 16, 0.8) 100%);
        backdrop-filter: blur(15px);
        -webkit-backdrop-filter: blur(15px);
        border: 1px solid rgba(102, 252, 241, 0.4);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        box-shadow: 0 15px 35px 0 rgba(102, 252, 241, 0.15);
        margin: 1.5rem 0;
        transition: all 0.3s ease;
    }
    
    .pred-value {
        color: #66fcf1;
        font-size: 3.6rem;
        font-weight: 800;
        text-shadow: 0 0 20px rgba(102, 252, 241, 0.5);
        margin: 0.8rem 0;
        font-family: 'Outfit', sans-serif;
    }
    
    /* ROI Badges */
    .roi-badge {
        display: inline-block;
        padding: 0.5rem 1.5rem;
        border-radius: 30px;
        font-weight: 700;
        font-size: 0.95rem;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        margin-top: 0.5rem;
    }
    
    .roi-blockbuster {
        background-color: rgba(0, 255, 200, 0.15);
        color: #00ffc8;
        border: 1px solid #00ffc8;
        box-shadow: 0 0 15px rgba(0, 255, 200, 0.2);
    }
    
    .roi-profitable {
        background-color: rgba(102, 252, 241, 0.15);
        color: #66fcf1;
        border: 1px solid #66fcf1;
        box-shadow: 0 0 15px rgba(102, 252, 241, 0.2);
    }
    
    .roi-risk {
        background-color: rgba(255, 75, 75, 0.15);
        color: #ff4b4b;
        border: 1px solid #ff4b4b;
        box-shadow: 0 0 15px rgba(255, 75, 75, 0.2);
    }
    
    /* Custom Sidebar styling elements */
    .sidebar-title {
        color: #66fcf1;
        font-weight: 600;
        font-size: 1.1rem;
        margin-top: 1.5rem;
        margin-bottom: 0.5rem;
        border-bottom: 1px solid rgba(102, 252, 241, 0.2);
        padding-bottom: 0.3rem;
    }
</style>
""", unsafe_allow_html=True)

# Path definitions
MODELS_DIR = "models"
DATA_DIR = "data"
MODEL_ASSETS_PATH = os.path.join(MODELS_DIR, "model_assets.joblib")
CLEANED_DATA_PATH = os.path.join(DATA_DIR, "cleaned_movies.csv")

# Helper to load trained ML model assets
@st.cache_resource
def load_ml_assets():
    # If the file does not exist, train the model dynamically
    if not os.path.exists(MODEL_ASSETS_PATH):
        try:
            from src.train import train_and_evaluate
            train_and_evaluate()
        except Exception as e:
            st.error(f"Pre-trained model assets not found. Failed to automatically train: {e}")
            return None
            
    try:
        return joblib.load(MODEL_ASSETS_PATH)
    except Exception as e:
        st.warning(f"Version mismatch or issue loading model assets ({e}). Re-training model dynamically in current environment...")
        try:
            from src.train import train_and_evaluate
            train_and_evaluate()
            return joblib.load(MODEL_ASSETS_PATH)
        except Exception as re_e:
            st.error(f"Dynamic re-training failed: {re_e}")
            return None

# Helper to load cleaned dataset for visualization
@st.cache_data
def load_historical_data():
    if not os.path.exists(CLEANED_DATA_PATH):
        try:
            from src.train import train_and_evaluate
            train_and_evaluate()
        except Exception:
            pass
            
    if not os.path.exists(CLEANED_DATA_PATH):
        return None
    try:
        df = pd.read_csv(CLEANED_DATA_PATH)
        # Parse genre lists (saved as string of lists)
        import ast
        df['genre_names'] = df['genre_names'].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
        return df
    except Exception as e:
        st.error(f"Error loading historical data: {e}")
        return None

METRICS_REPORT_PATH = os.path.join(MODELS_DIR, "metrics_report.json")

# Helper to load metrics report
@st.cache_data
def load_metrics_report():
    if os.path.exists(METRICS_REPORT_PATH):
        try:
            with open(METRICS_REPORT_PATH, 'r') as f:
                return json.load(f)
        except Exception:
            pass
    return None

# Load assets
assets = load_ml_assets()
df_historical = load_historical_data()
metrics_report = load_metrics_report()

# Initialize session state for prediction history
if 'pred_history' not in st.session_state:
    st.session_state['pred_history'] = []

# Header Section
st.markdown("""
<div class="header-container">
    <div class="header-title">🎬 Cinematic Revenue Predictor</div>
    <div class="header-subtitle">Analyze historical box office trends and predict worldwide movie revenue using machine learning.</div>
</div>
""", unsafe_allow_html=True)

if assets is None:
    st.warning("⚠️ **Model Assets Not Found!** Please run the training script `python src/train.py` in your terminal to train and save the model first.")
    st.stop()

# Set up tabs
tab_pred, tab_eda, tab_model = st.tabs(["🔮 Revenue Predictor", "📈 Historical Box Office EDA", "⚙️ Model Performance & Architecture"])

# Sidebar inputs
st.sidebar.markdown("<div class='sidebar-title'>🏷️ MOVIE METADATA</div>", unsafe_allow_html=True)
movie_title = st.sidebar.text_input("Movie Title", "Project Blockbuster")

# Toggle for pre-release vs post-release model
prediction_mode = st.sidebar.radio(
    "Prediction Stage",
    ["Pre-Release Mode", "Post-Release Mode (Advanced)"],
    help="Pre-Release Mode uses only facts known during production (budget, genres, runtime). Post-Release Mode uses post-release metrics (expected popularity, rating)."
)

is_post_mode = (prediction_mode == "Post-Release Mode (Advanced)")

# Sidebar main variables
st.sidebar.markdown("<div class='sidebar-title'>💰 BUDGET & DESIGNS</div>", unsafe_allow_html=True)
budget = st.sidebar.number_input(
    "Budget (USD)",
    min_value=10000,
    max_value=500000000,
    value=int(assets['medians']['budget']),
    step=100000,
    format="%d",
    help="Total production budget of the movie."
)

runtime = st.sidebar.slider(
    "Runtime (minutes)",
    min_value=15,
    max_value=300,
    value=int(assets['medians']['runtime']),
    help="Length of the film in minutes."
)

# Genres Multiselect
genres_list = assets['genre_list']
selected_genres = st.sidebar.multiselect(
    "Genres",
    genres_list,
    default=["Action", "Adventure", "Science Fiction"]
)

# Sidebar production details
st.sidebar.markdown("<div class='sidebar-title'>🏢 PRODUCTION DETAILS</div>", unsafe_allow_html=True)
num_companies = st.sidebar.slider(
    "Production Companies Count",
    min_value=1,
    max_value=10,
    value=int(assets['medians']['num_production_companies'])
)

num_countries = st.sidebar.slider(
    "Production Countries Count",
    min_value=1,
    max_value=5,
    value=int(assets['medians']['num_production_countries'])
)

num_languages = st.sidebar.slider(
    "Spoken Languages Count",
    min_value=1,
    max_value=6,
    value=int(assets['medians']['num_spoken_languages'])
)

has_homepage = st.sidebar.checkbox("Has Official Homepage?", value=True)
is_english = st.sidebar.checkbox("Original Language is English?", value=True)

# Release date inputs
st.sidebar.markdown("<div class='sidebar-title'>📅 RELEASE WINDOW</div>", unsafe_allow_html=True)
release_date = st.sidebar.date_input(
    "Release Date",
    datetime(2026, 6, 30)
)
release_year = release_date.year
release_month = release_date.month
release_day_of_week = release_date.weekday()

# Optional inputs if in Post-Release Mode
if is_post_mode:
    st.sidebar.markdown("<div class='sidebar-title'>📊 POST-RELEASE METRICS</div>", unsafe_allow_html=True)
    
    popularity = st.sidebar.slider(
        "Expected Popularity Score",
        min_value=0.0,
        max_value=1000.0,
        value=float(assets['medians']['popularity']),
        step=5.0,
        help="TMDB metric reflecting user searches, views, and social buzz."
    )
    
    vote_average = st.sidebar.slider(
        "Expected Vote Average (Rating)",
        min_value=0.0,
        max_value=10.0,
        value=float(assets['medians']['vote_average']),
        step=0.1,
        help="Average rating from users (0 to 10 scale)."
    )
    
    vote_count = st.sidebar.slider(
        "Expected Vote Count",
        min_value=0,
        max_value=20000,
        value=int(assets['medians']['vote_count']),
        step=100,
        help="Number of ratings given by users."
    )


# --- TAB 1: REVENUE PREDICTOR ---
with tab_pred:
    col_left, col_right = st.columns([1, 1.2])
    
    with col_left:
        st.subheader("💡 Movie Configuration Summary")
        
        # Display inputs in a nice summary table
        summary_data = {
            "Parameter": [
                "Movie Title", "Production Budget", "Runtime", "Genres", 
                "Release Month", "Production Companies", "Release Stage"
            ],
            "Value": [
                movie_title, f"${budget:,.0f}", f"{runtime} mins", 
                ", ".join(selected_genres) if selected_genres else "None Specified",
                release_date.strftime("%B"), f"{num_companies} company(ies)",
                "Post-Release Evaluation" if is_post_mode else "Pre-Release Production"
            ]
        }
        st.table(pd.DataFrame(summary_data))
        
        predict_btn = st.button("🚀 Predict Box Office Revenue", use_container_width=True)

    with col_right:
        if predict_btn:
            # Build input dictionary
            is_holiday = 1 if release_month in [5, 6, 7, 11, 12] else 0
            is_weekend = 1 if release_day_of_week in [4, 5, 6] else 0
            budget_ratio = budget / runtime if runtime > 0 else 0.0

            input_dict = {
                'budget': budget,
                'runtime': runtime,
                'release_year': release_year,
                'release_month': release_month,
                'release_day_of_week': release_day_of_week,
                'is_holiday_season': is_holiday,
                'is_weekend_release': is_weekend,
                'budget_runtime_ratio': budget_ratio,
                'num_genres': len(selected_genres),
                'num_production_companies': num_companies,
                'num_production_countries': num_countries,
                'num_spoken_languages': num_languages,
                'has_homepage': 1 if has_homepage else 0,
                'is_english': 1 if is_english else 0
            }
            
            # Add genres boolean indicators
            for g in genres_list:
                input_dict[f'genre_{g}'] = 1 if g in selected_genres else 0
                
            # Post release additional inputs
            if is_post_mode:
                input_dict['popularity'] = popularity
                input_dict['vote_average'] = vote_average
                input_dict['vote_count'] = vote_count
                
                # Fetch model and features
                model = assets['post_release_model']
                features_list = assets['post_release_features']
            else:
                model = assets['pre_release_model']
                features_list = assets['pre_release_features']
                
            # Create feature DataFrame in correct order
            input_df = pd.DataFrame([input_dict])[features_list]
            
            # Predict
            pred_rev = float(model.predict(input_df)[0])
            if pred_rev < 0:
                pred_rev = 0.0 # Revenue cannot be negative
                
            # Calculate ROI
            roi = ((pred_rev - budget) / budget) * 100
            
            # Classify ROI
            if roi >= 200:
                roi_class = "Blockbuster Potential 🚀"
                roi_style = "roi-blockbuster"
            elif roi >= 0:
                roi_class = "Profitable 📈"
                roi_style = "roi-profitable"
            else:
                roi_class = "Financial Risk ⚠️"
                roi_style = "roi-risk"
                
            st.markdown(f"""
            <div class="pred-card">
                <h3>Predicted Worldwide Revenue for <strong>{movie_title}</strong></h3>
                <div class="pred-value">${pred_rev:,.0f}</div>
                <p>Calculated ROI: <strong>{roi:.1f}%</strong></p>
                <div class="roi-badge {roi_style}">{roi_class}</div>
            </div>
            """, unsafe_allow_html=True)
            
            # Add to history
            history_item = {
                'Timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'Movie Title': movie_title,
                'Prediction Mode': prediction_mode,
                'Budget (USD)': budget,
                'Runtime (mins)': runtime,
                'Genres': ", ".join(selected_genres) if selected_genres else "None",
                'Predicted Revenue (USD)': pred_rev,
                'ROI (%)': roi,
                'ROI Class': roi_class
            }
            # Append only if it is not a duplicate of the last entry
            if not st.session_state['pred_history'] or st.session_state['pred_history'][-1]['Movie Title'] != movie_title or st.session_state['pred_history'][-1]['Budget (USD)'] != budget or abs(st.session_state['pred_history'][-1]['Predicted Revenue (USD)'] - pred_rev) > 1e-2:
                st.session_state['pred_history'].append(history_item)

            # Highlight with a plotly scatter plot
            if df_historical is not None:
                st.write("### Predicted Movie vs Historical Data")
                # Filter down historical data for faster plotting
                df_plot = df_historical.sample(min(len(df_historical), 1500), random_state=42).copy()
                
                fig_scatter = px.scatter(
                    df_plot,
                    x='budget',
                    y='revenue',
                    hover_name='title',
                    opacity=0.45,
                    labels={'budget': 'Production Budget (USD)', 'revenue': 'Worldwide Revenue (USD)'},
                    color='popularity' if is_post_mode else 'vote_average',
                    color_continuous_scale='Viridis',
                    title=f"Where '{movie_title}' Fits in the Box Office Landscape"
                )
                
                # Add the user's predicted point
                fig_scatter.add_scatter(
                    x=[budget],
                    y=[pred_rev],
                    mode='markers+text',
                    name='Your Prediction',
                    text=[f"★ {movie_title}"],
                    textposition="top center",
                    marker=dict(
                        color='#e0aaff',
                        size=18,
                        symbol='star',
                        line=dict(color='#ffffff', width=2)
                    )
                )
                
                fig_scatter.update_layout(
                    template='plotly_dark',
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.08)'),
                    yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.08)'),
                    height=500
                )
                
                st.plotly_chart(fig_scatter, use_container_width=True)
                
                # --- RELEASE WINDOW OPTIMIZATION ---
                st.write("---")
                st.write("### 📅 Release Window Sensitivity Analysis")
                st.write("Below is a simulation of the predicted revenue if you release this same movie in different months of the year, keeping all other configurations identical.")
                
                sim_months = list(range(1, 13))
                sim_revenues = []
                
                # Run simulation
                for m in sim_months:
                    sim_dict = input_dict.copy()
                    sim_dict['release_month'] = m
                    sim_dict['is_holiday_season'] = 1 if m in [5, 6, 7, 11, 12] else 0
                    
                    sim_df = pd.DataFrame([sim_dict])[features_list]
                    sim_pred = float(model.predict(sim_df)[0])
                    if sim_pred < 0:
                        sim_pred = 0.0
                    sim_revenues.append(sim_pred)
                    
                # Create a dataframe for plotting
                month_names_map = {
                    1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'May', 6: 'Jun',
                    7: 'Jul', 8: 'Aug', 9: 'Sep', 10: 'Oct', 11: 'Nov', 12: 'Dec'
                }
                df_sim = pd.DataFrame({
                    'Month Number': sim_months,
                    'Month': [month_names_map[month_num] for month_num in sim_months],
                    'Predicted Revenue (USD)': sim_revenues
                })
                
                # Find the best month
                best_idx = df_sim['Predicted Revenue (USD)'].idxmax()
                best_month = df_sim.loc[best_idx, 'Month']
                best_revenue = df_sim.loc[best_idx, 'Predicted Revenue (USD)']
                current_month_name = month_names_map[release_month]
                current_revenue = df_sim.loc[release_month - 1, 'Predicted Revenue (USD)']
                
                # Plot the line chart
                fig_sim = px.line(
                    df_sim,
                    x='Month',
                    y='Predicted Revenue (USD)',
                    markers=True,
                    title="Simulated Predicted Revenue by Release Month",
                    labels={'Predicted Revenue (USD)': 'Predicted Revenue (USD)'}
                )
                
                # Highlight current month and best month
                fig_sim.add_scatter(
                    x=[current_month_name],
                    y=[current_revenue],
                    mode='markers+text',
                    name='Current Choice',
                    text=['Current Choice'],
                    textposition='top left',
                    marker=dict(color='#ff4b4b', size=12, symbol='circle')
                )
                fig_sim.add_scatter(
                    x=[best_month],
                    y=[best_revenue],
                    mode='markers+text',
                    name='Optimal Choice',
                    text=['Optimal Choice'],
                    textposition='bottom right',
                    marker=dict(color='#00ffc8', size=14, symbol='star')
                )
                
                fig_sim.update_layout(
                    template='plotly_dark',
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
                    yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
                    height=450
                )
                
                st.plotly_chart(fig_sim, use_container_width=True)
                
                # Actionable advice message
                if best_month != current_month_name:
                    diff = best_revenue - current_revenue
                    if diff > 100000:
                        st.success(f"💡 **Optimization Insight:** Releasing in **{best_month}** instead of **{current_month_name}** is projected to increase worldwide box office revenue by **${diff:,.0f}** (+{(diff/current_revenue)*100:.1f}%).")
                    else:
                        st.info(f"💡 **Insight:** Releasing in **{best_month}** is projected to be slightly more optimal than **{current_month_name}**.")
                else:
                    st.success(f"🎉 **Optimization Insight:** Excellent choice! **{current_month_name}** is simulated as the optimal release month for this movie configuration.")
        else:
            st.info("👈 Set your movie details in the sidebar and click the **Predict Box Office Revenue** button to see the forecast!")
            
    # Add Prediction History Section below the columns layout
    st.markdown("---")
    st.write("### 📚 Prediction History & Comparison")
    if st.session_state['pred_history']:
        df_hist = pd.DataFrame(st.session_state['pred_history'])
        # Sort history so newest is first
        df_hist = df_hist.iloc[::-1].reset_index(drop=True)
        
        st.dataframe(
            df_hist.style.format({
                'Budget (USD)': '${:,.0f}',
                'Predicted Revenue (USD)': '${:,.0f}',
                'ROI (%)': '{:.2f}%'
            }),
            use_container_width=True
        )
        
        col_act1, col_act2, _ = st.columns([1.5, 1.5, 5])
        with col_act1:
            csv_data = df_hist.to_csv(index=False).encode('utf-8')
            st.download_button(
                "📥 Export Comparison CSV",
                data=csv_data,
                file_name="movie_predictions_history.csv",
                mime="text/csv",
                use_container_width=True
            )
        with col_act2:
            if st.button("🗑️ Clear Prediction History", use_container_width=True):
                st.session_state['pred_history'] = []
                if hasattr(st, 'rerun'):
                    st.rerun()
                else:
                    st.experimental_rerun()
    else:
        st.info("No predictions in history yet. Adjust parameters in the sidebar and click predict to log items.")


# --- TAB 2: HISTORICAL EDA ---
with tab_eda:
    st.subheader("📊 Exploratory Insights from TMDB Historical Database")
    
    if df_historical is None:
        st.warning("Cleaned historical dataset not found for visualizations. Please ensure `data/cleaned_movies.csv` exists.")
    else:
        col_eda1, col_eda2 = st.columns(2)
        
        with col_eda1:
            # 1. Budget vs Revenue with Trendline
            st.write("#### Budget vs Revenue Correlation")
            fig_trend = px.scatter(
                df_historical, 
                x='budget', 
                y='revenue', 
                trendline="ols",
                trendline_color_override="#ff79c6",
                labels={'budget': 'Budget (USD)', 'revenue': 'Revenue (USD)'},
                opacity=0.5,
                color='vote_average',
                color_continuous_scale='Bluered'
            )
            fig_trend.update_layout(
                template='plotly_dark',
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
                yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
            )
            st.plotly_chart(fig_trend, use_container_width=True)
            
            # 2. Release Month Seasonality
            st.write("#### Box Office Seasonality (Average Revenue by Month)")
            monthly_rev = df_historical.groupby('release_month')['revenue'].mean().reset_index()
            # Map month numbers to names
            month_names = {
                1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'May', 6: 'Jun',
                7: 'Jul', 8: 'Aug', 9: 'Sep', 10: 'Oct', 11: 'Nov', 12: 'Dec'
            }
            monthly_rev['Month'] = monthly_rev['release_month'].map(month_names)
            
            fig_month = px.line(
                monthly_rev,
                x='Month',
                y='revenue',
                markers=True,
                labels={'revenue': 'Average Revenue (USD)'},
                title='Highs and Lows: Best Months to Release a Movie'
            )
            fig_month.update_traces(line_color='#66fcf1', marker=dict(color='#8a2be2', size=8))
            fig_month.update_layout(
                template='plotly_dark',
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
                yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
            )
            st.plotly_chart(fig_month, use_container_width=True)
            
        with col_eda2:
            # 3. Revenue by Genre
            st.write("#### Average Revenue by Genre")
            # We need to expand genres
            genre_flat = []
            for idx, row in df_historical.iterrows():
                for g in row['genre_names']:
                    genre_flat.append({'genre': g, 'revenue': row['revenue']})
            df_genre_flat = pd.DataFrame(genre_flat)
            genre_avg = df_genre_flat.groupby('genre')['revenue'].mean().sort_values(ascending=False).reset_index()
            
            fig_genre = px.bar(
                genre_avg,
                x='revenue',
                y='genre',
                orientation='h',
                color='revenue',
                color_continuous_scale='Purples',
                labels={'revenue': 'Average Revenue (USD)', 'genre': 'Genre'}
            )
            fig_genre.update_layout(
                template='plotly_dark',
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                yaxis={'categoryorder': 'total ascending'},
                xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
            )
            st.plotly_chart(fig_genre, use_container_width=True)
            
            # 4. Average ROI by Runtime
            st.write("#### Budget vs Runtime vs Revenue")
            fig_bubble = px.scatter(
                df_historical.sample(min(len(df_historical), 800), random_state=42),
                x='runtime',
                y='revenue',
                size='budget',
                color='vote_average',
                labels={'runtime': 'Runtime (mins)', 'revenue': 'Revenue (USD)'},
                opacity=0.6,
                color_continuous_scale='Viridis'
            )
            fig_bubble.update_layout(
                template='plotly_dark',
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
                yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
            )
            st.plotly_chart(fig_bubble, use_container_width=True)


# --- TAB 3: PERFORMANCE ---
with tab_model:
    st.subheader("⚙️ Model Architecture & Technical Performance")
    
    display_metrics = metrics_report if metrics_report is not None else assets.get('metrics', {})
    
    col_perf1, col_perf2 = st.columns(2)
    
    with col_perf1:
        st.write("### 🏗️ Pre-Release Model Details")
        st.write(f"**Model Algorithm:** {display_metrics['pre_release']['model_name']} Regressor")
        st.write("This model is trained exclusively on features available **during production phase**, prior to any public release or screenings.")
        
        # Display metrics inside cards
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"""
            <div style="background:rgba(31,40,51,0.4); padding:1rem; border-radius:10px; border-left:4px solid #66fcf1; text-align:center;">
                <div style="font-size:0.8rem; color:#aaa;">R² SCORE</div>
                <div style="font-size:1.4rem; font-weight:700; color:#fff;">{display_metrics['pre_release']['r2']:.4f}</div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div style="background:rgba(31,40,51,0.4); padding:1rem; border-radius:10px; border-left:4px solid #66fcf1; text-align:center;">
                <div style="font-size:0.8rem; color:#aaa;">MAE (USD)</div>
                <div style="font-size:1.15rem; font-weight:700; color:#fff;">${display_metrics['pre_release']['mae']/1e6:.1f}M</div>
            </div>
            """, unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div style="background:rgba(31,40,51,0.4); padding:1rem; border-radius:10px; border-left:4px solid #66fcf1; text-align:center;">
                <div style="font-size:0.8rem; color:#aaa;">RMSE (USD)</div>
                <div style="font-size:1.15rem; font-weight:700; color:#fff;">${display_metrics['pre_release']['rmse']/1e6:.1f}M</div>
            </div>
            """, unsafe_allow_html=True)
            
        # Feature Importance Plot
        st.write("#### Feature Contribution")
        df_imp_pre = pd.DataFrame(assets['feature_importances_pre'])
        fig_imp_pre = px.bar(
            df_imp_pre.head(10),
            x='Importance',
            y='Feature',
            orientation='h',
            color='Importance',
            color_continuous_scale='Teal'
        )
        fig_imp_pre.update_layout(
            template='plotly_dark',
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            yaxis={'categoryorder': 'total ascending'},
            xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
        )
        st.plotly_chart(fig_imp_pre, use_container_width=True)

    with col_perf2:
        st.write("### 🚀 Post-Release Model Details")
        st.write(f"**Model Algorithm:** {display_metrics['post_release']['model_name']} Regressor")
        st.write("This model integrates **post-release user engagement** metrics (popularity, audience rating, vote counts) to refine forecasts.")
        
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"""
            <div style="background:rgba(31,40,51,0.4); padding:1rem; border-radius:10px; border-left:4px solid #bd93f9; text-align:center;">
                <div style="font-size:0.8rem; color:#aaa;">R² SCORE</div>
                <div style="font-size:1.4rem; font-weight:700; color:#fff;">{display_metrics['post_release']['r2']:.4f}</div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div style="background:rgba(31,40,51,0.4); padding:1rem; border-radius:10px; border-left:4px solid #bd93f9; text-align:center;">
                <div style="font-size:0.8rem; color:#aaa;">MAE (USD)</div>
                <div style="font-size:1.15rem; font-weight:700; color:#fff;">${display_metrics['post_release']['mae']/1e6:.1f}M</div>
            </div>
            """, unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div style="background:rgba(31,40,51,0.4); padding:1rem; border-radius:10px; border-left:4px solid #bd93f9; text-align:center;">
                <div style="font-size:0.8rem; color:#aaa;">RMSE (USD)</div>
                <div style="font-size:1.15rem; font-weight:700; color:#fff;">${display_metrics['post_release']['rmse']/1e6:.1f}M</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.write("#### Feature Contribution")
        df_imp_post = pd.DataFrame(assets['feature_importances_post'])
        fig_imp_post = px.bar(
            df_imp_post.head(10),
            x='Importance',
            y='Feature',
            orientation='h',
            color='Importance',
            color_continuous_scale='Purples'
        )
        fig_imp_post.update_layout(
            template='plotly_dark',
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            yaxis={'categoryorder': 'total ascending'},
            xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
        )
        st.plotly_chart(fig_imp_post, use_container_width=True)
