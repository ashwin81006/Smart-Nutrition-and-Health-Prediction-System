# Smart Nutrition and Health Prediction System

A web application built using Python, Flask, and Machine Learning to evaluate food healthiness, identify processed foods, and forecast user weight trends over time. This project was developed as a college-level machine learning and data science project.

---

## Overview

The system uses food nutritional data (based on Open Food Facts) to help users understand what they eat. It provides:
- **Nutri-Score Prediction**: Classifies foods into grades (A to E) using a Random Forest model.
- **Processed Food Detection**: Predicts whether a food item is natural or ultra-processed using Logistic Regression and Decision Tree models.
- **Health Trend Forecasting**: Predicts future weight changes using time-series modeling (ARIMA) based on daily calorie intake.
- **Visual Analytics**: Displays interactive charts and statistics about nutrients and additives.

---

## Features

### 1. 🥗 Food Health Scanner
- **Search or Manual Entry**: Search existing food products from the dataset or manually type in nutrient values (calories, fat, sugar, protein, salt, etc.).
- **Nutri-Score Rating**: Predicts the food grade from **A (Best)** to **E (Worst)**.
- **Explainable Results**: Explains the reason for the score (e.g., high sugar, high saturated fat, low fiber).
- **Additive & Ingredient Check**: Detects common preservatives, artificial sweeteners, and E-number additives.
- **Healthy Recommendations**: Suggests healthier alternative products with a similar calorie profile.

### 2. 🔬 Processed Food Predictor
- Uses an ensemble of **Logistic Regression** and **Decision Tree** models.
- Predicts whether a product is **Natural / Minimally Processed** or **Ultra-Processed**.
- Displays confidence percentages, model feature importance, and nutritional red flags.

### 3. 📊 Dataset Insights Dashboard
- Interactive charts powered by **Plotly**:
  - Nutri-Score distribution across products.
  - Ratio of processed vs. natural foods.
  - Sugar vs. fat correlation scatter plot.
  - Average protein, fiber, sugar, and fat levels by grade.
  - Additive count heatmap across different food grades.

### 4. 📈 Weight & Health Forecast
- Upload a CSV file with historical daily calorie intake and weight (a sample `dataset.csv` is included).
- Uses an **ARIMA(3,1,1)** time-series model to forecast weight for the next 7 days.
- Compares user calorie consumption against baseline patterns and provides actionable advice.

---

## Tech Stack

- **Backend**: Python 3.10+, Flask
- **Machine Learning**: Scikit-Learn (Random Forest, Logistic Regression, Decision Tree)
- **Time-Series Analysis**: Statsmodels (ARIMA)
- **Data Manipulation**: Pandas, NumPy
- **Visualizations**: Plotly (Interactive Web Charts)
- **Frontend**: HTML5, CSS3, Jinja2 Templates

---

## Project Structure

```text
Smart-Nutrition-and-Health-Prediction-System/
├── app.py                   # Main Flask application, routes, and ML models
├── cleaned_food_data.csv    # Food nutrition dataset
├── dataset.csv              # Sample 15-day calorie and weight log for forecasting
├── requirements.txt         # Required Python packages
├── README.md                # Project documentation
└── templates/               # HTML web pages (Jinja2)
    ├── base.html            # Base layout with sidebar navigation
    ├── index.html           # Food health scanner (search & manual input)
    ├── dashboard.html       # Dataset insights and Plotly charts
    ├── prediction.html      # Processed food prediction page
    └── forecast.html        # Weight forecasting page
```

---

## How to Run

### 1. Prerequisites

Make sure you have Python (version 3.10 or higher) installed on your system.

### 2. Clone the Repository

```bash
git clone https://github.com/ashwin81006/Smart-Nutrition-and-Health-Prediction-System.git
cd Smart-Nutrition-and-Health-Prediction-System
```

### 3. Create a Virtual Environment (Optional but Recommended)

```bash
python -m venv .venv
# On Windows:
.\.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
python app.py
```

After running the command, open your browser and go to:
```text
http://127.0.0.1:5000/
```

---

## How to Test the Features

1. **Food Scanner (`/`)**: Select any product from the dropdown (e.g., cereals, juices) or enter nutrition values manually and click **Analyze**.
2. **Processed Food Classifier (`/prediction`)**: Enter values for fat, sugar, protein, and additives to test if the model classifies the food as processed or natural.
3. **Weight Forecast (`/forecast`)**: Click **Choose File**, upload the included `dataset.csv` file, and click **Upload & Predict** to see the 7-day ARIMA weight forecast.
4. **Insights (`/insights`)**: View overall dataset charts and nutrient breakdowns.

---

## Notes

- When the application starts, it loads and trains the models on `cleaned_food_data.csv` once in memory. This initial startup may take a few seconds.
- The `dataset.csv` file included in the root directory can be used directly as a sample upload for the Weight Forecast feature.
