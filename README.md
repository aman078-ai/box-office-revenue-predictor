# 🎬 Cinematic Revenue Predictor

A premium machine learning web application that predicts worldwide movie box office revenues using historical data from The Movie Database (TMDB). Built with Python, Scikit-Learn, Plotly, and Streamlit.

![Streamlit UI](https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![ML](https://img.shields.io/badge/ML-Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Visuals](https://img.shields.io/badge/Visuals-Plotly-3F4F75?style=for-the-badge&logo=Plotly&logoColor=white)

---

## 🌟 Features

- **Dual Prediction Stages:**
  - **Pre-Release Mode:** Predicts revenue during the planning/production phase based on facts like budget, runtime, genres, release date, and production scale.
  - **Post-Release Mode:** Integrates post-release metrics (expected popularity score, audience rating, vote counts) to generate refined forecasts.
- **Return on Investment (ROI) Analysis:** Dynamically labels predictions into blockbuster potential, profitable, or high financial risk.
- **Plotly Visualizations:**
  - Dynamic positioning plot showing where your predicted movie sits in the overall box office landscape.
  - Interactive EDA charts: Budget vs. Revenue correlation, revenue seasonality by release month, average revenue by genre, and bubble plots.
- **Model Performance Tab:** Displays real-time feature contributions and key performance metrics (R², MAE, RMSE) for both trained models.

---

## 🛠️ Tech Stack & Model Performance

We trained and evaluated multiple models (Random Forest and Gradient Boosting Regressors) on the TMDB 5000 Movies dataset and saved the best-performing ones:

*   **Pre-Release Model:** Random Forest Regressor
    *   **R² Score:** `0.5403`
    *   **Mean Absolute Error (MAE):** `$79,923,344.20`
*   **Post-Release Model:** Gradient Boosting Regressor
    *   **R² Score:** `0.7433`
    *   **Mean Absolute Error (MAE):** `$56,901,125.33`

---

## 🚀 Getting Started

### Prerequisites
Make sure you have Python 3.8+ installed on your system.

### 1. Clone & Set Up Directory
Open your terminal and navigate to the project directory:
```bash
cd "Box office Revenue pred"
```

### 2. Install Dependencies
Install all required packages from the requirements file:
```bash
pip install -r requirements.txt
```

### 3. (Optional) Re-Train the Models
The project comes with a pre-trained `models/model_assets.joblib` file. If you wish to re-train the models with the latest data, run:
```bash
python src/train.py
```

### 4. Run the Streamlit Web App
Launch the interactive web application locally:
```bash
streamlit run src/app.py
```
This will open the web app automatically in your default browser at `http://localhost:8501`.

---

## 💻 Pushing to GitHub

To push this project to your GitHub account:

1.  **Create a Repository on GitHub:**
    *   Go to [github.com](https://github.com) and create a new repository named `box-office-revenue-predictor`.
    *   *Do NOT* initialize it with a README, `.gitignore`, or license (since these are already in your project).
2.  **Link and Push:**
    Open your terminal in the project directory and run:
    ```bash
    # Rename your default branch to main
    git branch -M main

    # Link your local repo to GitHub (replace with your username/repo name)
    git remote add origin https://github.com/YOUR_GITHUB_USERNAME/box-office-revenue-predictor.git

    # Push to GitHub
    git push -u origin main
    ```

---

## 🌐 Deploying to Streamlit Community Cloud

Once your project is on GitHub, you can host it for free on Streamlit Community Cloud:

1.  Go to [share.streamlit.io](https://share.streamlit.io/) and log in (link it to your GitHub account).
2.  Click **"Create app"** in the top right.
3.  Select your repository (`box-office-revenue-predictor`), branch (`main`), and set the main file path to:
    `src/app.py`
4.  Click **"Deploy!"**
5.  Your application will be live on a public URL in less than 2 minutes!
