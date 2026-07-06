import os
import urllib.request
import pandas as pd
import numpy as np
import ast
import json
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Define directories
DATA_DIR = "data"
MODELS_DIR = "models"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

DATASET_URL = "https://raw.githubusercontent.com/alura-cursos/data-science-analise-exploratoria/main/Aula_0/tmdb_5000_movies.csv"
DATA_PATH = os.path.join(DATA_DIR, "tmdb_5000_movies.csv")

# Global list of top genres used for encoding
TOP_GENRES = [
    'Action', 'Adventure', 'Fantasy', 'Science Fiction', 'Crime', 
    'Drama', 'Thriller', 'Comedy', 'Romance', 'Family', 
    'Animation', 'Horror', 'Mystery'
]

def download_dataset():
    if not os.path.exists(DATA_PATH):
        print(f"Downloading dataset from {DATASET_URL}...")
        urllib.request.urlretrieve(DATASET_URL, DATA_PATH)
        print("Download complete.")
    else:
        print("Dataset already exists locally.")

def parse_json_col(val):
    if pd.isna(val):
        return []
    try:
        return ast.literal_eval(val)
    except (ValueError, SyntaxError):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return []

def preprocess_data(df):
    print("Preprocessing data...")
    # Filter out rows with budget or revenue as 0
    df_clean = df[(df['budget'] > 0) & (df['revenue'] > 0)].copy()
    
    # Parse genres
    df_clean['genres_parsed'] = df_clean['genres'].apply(parse_json_col)
    df_clean['genre_names'] = df_clean['genres_parsed'].apply(
        lambda x: [item['name'] for item in x] if isinstance(x, list) else []
    )
    
    # Create binary indicators for top genres
    for g in TOP_GENRES:
        df_clean[f'genre_{g}'] = df_clean['genre_names'].apply(lambda x: 1 if g in x else 0)
        
    df_clean['num_genres'] = df_clean['genre_names'].apply(len)
    
    # Parse production companies
    df_clean['companies_parsed'] = df_clean['production_companies'].apply(parse_json_col)
    df_clean['num_production_companies'] = df_clean['companies_parsed'].apply(
        lambda x: len(x) if isinstance(x, list) else 0
    )
    
    # Parse production countries
    df_clean['countries_parsed'] = df_clean['production_countries'].apply(parse_json_col)
    df_clean['num_production_countries'] = df_clean['countries_parsed'].apply(
        lambda x: len(x) if isinstance(x, list) else 0
    )
    
    # Parse spoken languages
    df_clean['languages_parsed'] = df_clean['spoken_languages'].apply(parse_json_col)
    df_clean['num_spoken_languages'] = df_clean['languages_parsed'].apply(
        lambda x: len(x) if isinstance(x, list) else 0
    )
    
    # Parse dates
    df_clean['release_date'] = pd.to_datetime(df_clean['release_date'], errors='coerce')
    median_date = df_clean['release_date'].median()
    df_clean['release_date'] = df_clean['release_date'].fillna(median_date)
    
    df_clean['release_year'] = df_clean['release_date'].dt.year
    df_clean['release_month'] = df_clean['release_date'].dt.month
    df_clean['release_day_of_week'] = df_clean['release_date'].dt.dayofweek
    
    # New engineered features
    df_clean['is_holiday_season'] = df_clean['release_month'].apply(lambda x: 1 if x in [5, 6, 7, 11, 12] else 0)
    df_clean['is_weekend_release'] = df_clean['release_day_of_week'].apply(lambda x: 1 if x in [4, 5, 6] else 0)
    
    # Basic features
    df_clean['has_homepage'] = df_clean['homepage'].apply(lambda x: 1 if pd.notna(x) and str(x).strip() != '' else 0)
    df_clean['is_english'] = df_clean['original_language'].apply(lambda x: 1 if x == 'en' else 0)
    
    # Fill remaining numerical NaNs with median
    num_cols = ['runtime', 'popularity', 'vote_average', 'vote_count']
    for col in num_cols:
        df_clean[col] = df_clean[col].fillna(df_clean[col].median())
        
    df_clean['budget_runtime_ratio'] = df_clean.apply(
        lambda row: row['budget'] / row['runtime'] if row['runtime'] > 0 else 0.0, axis=1
    )
        
    return df_clean

def train_and_evaluate():
    download_dataset()
    df_raw = pd.read_csv(DATA_PATH)
    df = preprocess_data(df_raw)
    
    # Save a simplified dataset for the Streamlit app's EDA tab
    cleaned_data_path = os.path.join(DATA_DIR, "cleaned_movies.csv")
    print(f"Saving cleaned dataset for app to {cleaned_data_path}...")
    df[['title', 'budget', 'revenue', 'popularity', 'vote_average', 'vote_count', 'runtime', 'release_year', 'release_month', 'genre_names']].to_csv(cleaned_data_path, index=False)
    
    # Features lists
    genre_features = [f'genre_{g}' for g in TOP_GENRES]
    
    pre_release_features = [
        'budget', 'runtime', 'release_year', 'release_month', 'release_day_of_week',
        'is_holiday_season', 'is_weekend_release', 'budget_runtime_ratio',
        'num_genres', 'num_production_companies', 'num_production_countries', 
        'num_spoken_languages', 'has_homepage', 'is_english'
    ] + genre_features
    
    post_release_features = pre_release_features + ['popularity', 'vote_average', 'vote_count']
    
    target = 'revenue'
    
    print(f"Dataset cleaned size: {df.shape[0]} movies.")
    
    # Split the dataset
    X_pre = df[pre_release_features]
    X_post = df[post_release_features]
    y = df[target]
    
    # Train-test split
    X_train_pre, X_test_pre, y_train, y_test = train_test_split(X_pre, y, test_size=0.2, random_state=42)
    X_train_post, X_test_post, _, _ = train_test_split(X_post, y, test_size=0.2, random_state=42)
    
    # Define models
    rf_pre = RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1)
    gb_pre = GradientBoostingRegressor(n_estimators=100, learning_rate=0.08, max_depth=6, random_state=42)
    hgb_pre = HistGradientBoostingRegressor(max_iter=150, max_depth=6, random_state=42)
    
    rf_post = RandomForestRegressor(n_estimators=150, max_depth=15, random_state=42, n_jobs=-1)
    gb_post = GradientBoostingRegressor(n_estimators=120, learning_rate=0.08, max_depth=6, random_state=42)
    hgb_post = HistGradientBoostingRegressor(max_iter=150, max_depth=8, random_state=42)
    
    print("\n--- Training Pre-Release Model ---")
    rf_pre.fit(X_train_pre, y_train)
    gb_pre.fit(X_train_pre, y_train)
    hgb_pre.fit(X_train_pre, y_train)
    
    rf_pre_preds = rf_pre.predict(X_test_pre)
    gb_pre_preds = gb_pre.predict(X_test_pre)
    hgb_pre_preds = hgb_pre.predict(X_test_pre)
    
    rf_pre_r2 = r2_score(y_test, rf_pre_preds)
    gb_pre_r2 = r2_score(y_test, gb_pre_preds)
    hgb_pre_r2 = r2_score(y_test, hgb_pre_preds)
    
    print(f"Random Forest - R2: {rf_pre_r2:.4f} | MAE: ${mean_absolute_error(y_test, rf_pre_preds):,.2f}")
    print(f"Gradient Boosting - R2: {gb_pre_r2:.4f} | MAE: ${mean_absolute_error(y_test, gb_pre_preds):,.2f}")
    print(f"Hist Gradient Boosting - R2: {hgb_pre_r2:.4f} | MAE: ${mean_absolute_error(y_test, hgb_pre_preds):,.2f}")
    
    # Select best pre-release model
    pre_models = {
        "Random Forest": (rf_pre, rf_pre_r2, rf_pre_preds),
        "Gradient Boosting": (gb_pre, gb_pre_r2, gb_pre_preds),
        "Hist Gradient Boosting": (hgb_pre, hgb_pre_r2, hgb_pre_preds)
    }
    best_pre_name = max(pre_models, key=lambda k: pre_models[k][1])
    best_pre_model, best_pre_r2, best_pre_preds = pre_models[best_pre_name]
    print(f"Selected Best Pre-Release Model: {best_pre_name}")
    
    print("\n--- Training Post-Release (Advanced) Model ---")
    rf_post.fit(X_train_post, y_train)
    gb_post.fit(X_train_post, y_train)
    hgb_post.fit(X_train_post, y_train)
    
    rf_post_preds = rf_post.predict(X_test_post)
    gb_post_preds = gb_post.predict(X_test_post)
    hgb_post_preds = hgb_post.predict(X_test_post)
    
    rf_post_r2 = r2_score(y_test, rf_post_preds)
    gb_post_r2 = r2_score(y_test, gb_post_preds)
    hgb_post_r2 = r2_score(y_test, hgb_post_preds)
    
    print(f"Random Forest - R2: {rf_post_r2:.4f} | MAE: ${mean_absolute_error(y_test, rf_post_preds):,.2f}")
    print(f"Gradient Boosting - R2: {gb_post_r2:.4f} | MAE: ${mean_absolute_error(y_test, gb_post_preds):,.2f}")
    print(f"Hist Gradient Boosting - R2: {hgb_post_r2:.4f} | MAE: ${mean_absolute_error(y_test, hgb_post_preds):,.2f}")
    
    # Select best post-release model
    post_models = {
        "Random Forest": (rf_post, rf_post_r2, rf_post_preds),
        "Gradient Boosting": (gb_post, gb_post_r2, gb_post_preds),
        "Hist Gradient Boosting": (hgb_post, hgb_post_r2, hgb_post_preds)
    }
    best_post_name = max(post_models, key=lambda k: post_models[k][1])
    best_post_model, best_post_r2, best_post_preds = post_models[best_post_name]
    print(f"Selected Best Post-Release Model: {best_post_name}")
    
    # Collect performance metrics for app display
    metrics = {
        'pre_release': {
            'model_name': best_pre_name,
            'r2': float(best_pre_r2),
            'mae': float(mean_absolute_error(y_test, best_pre_preds)),
            'rmse': float(np.sqrt(mean_squared_error(y_test, best_pre_preds))),
        },
        'post_release': {
            'model_name': best_post_name,
            'r2': float(best_post_r2),
            'mae': float(mean_absolute_error(y_test, best_post_preds)),
            'rmse': float(np.sqrt(mean_squared_error(y_test, best_post_preds))),
        }
    }
    
    # Save the metrics to a JSON file
    metrics_path = os.path.join(MODELS_DIR, "metrics_report.json")
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"Saved metrics report to {metrics_path}")
    
    # Get feature importance for pre-release (with fallback)
    if hasattr(best_pre_model, 'feature_importances_'):
        pre_importances = best_pre_model.feature_importances_
    else:
        print("Computing permutation importance for Pre-Release model...")
        pre_importances = permutation_importance(best_pre_model, X_test_pre, y_test, n_repeats=5, random_state=42, n_jobs=-1).importances_mean
        
    if hasattr(best_post_model, 'feature_importances_'):
        post_importances = best_post_model.feature_importances_
    else:
        print("Computing permutation importance for Post-Release model...")
        post_importances = permutation_importance(best_post_model, X_test_post, y_test, n_repeats=5, random_state=42, n_jobs=-1).importances_mean
    
    importance_df_pre = pd.DataFrame({
        'Feature': pre_release_features,
        'Importance': pre_importances
    }).sort_values('Importance', ascending=False).to_dict(orient='records')
    
    importance_df_post = pd.DataFrame({
        'Feature': post_release_features,
        'Importance': post_importances
    }).sort_values('Importance', ascending=False).to_dict(orient='records')
    
    # Save the assets
    assets = {
        'pre_release_model': best_pre_model,
        'post_release_model': best_post_model,
        'pre_release_features': pre_release_features,
        'post_release_features': post_release_features,
        'genre_list': TOP_GENRES,
        'metrics': metrics,
        'feature_importances_pre': importance_df_pre,
        'feature_importances_post': importance_df_post,
        # Median values for default fields in inference
        'medians': {
            'budget': float(df['budget'].median()),
            'runtime': float(df['runtime'].median()),
            'popularity': float(df['popularity'].median()),
            'vote_average': float(df['vote_average'].median()),
            'vote_count': float(df['vote_count'].median()),
            'num_production_companies': float(df['num_production_companies'].median()),
            'num_production_countries': float(df['num_production_countries'].median()),
            'num_spoken_languages': float(df['num_spoken_languages'].median())
        }
    }
    
    assets_path = os.path.join(MODELS_DIR, "model_assets.joblib")
    print(f"Saving model assets to {assets_path}...")
    joblib.dump(assets, assets_path)
    print("Model assets saved successfully.")

if __name__ == "__main__":
    train_and_evaluate()
