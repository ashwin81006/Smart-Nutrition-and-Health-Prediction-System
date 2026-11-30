# Smart Nutrition and Health Prediction System

A web application built using Python, Flask, and Machine Learning to evaluate food healthiness, identify processed foods, and forecast user weight trends over time.

---

## Overview

The system uses food nutritional data (based on Open Food Facts) to help users understand what they eat. It provides:
- **Nutri-Score Prediction**: Classifies foods into grades (A to E) using a Random Forest model.
- **Processed Food Detection**: Predicts whether a food item is natural or ultra-processed using Logistic Regression and Decision Tree models.
- **Health Trend Forecasting**: Predicts future weight changes using time-series modeling (ARIMA) based on daily calorie intake.
- **Visual Analytics**: Displays interactive charts and statistics about nutrients and additives.
- **Data Explorer**: Interactive filtering and exploration of the food dataset.
- **Model Insights**: Detailed model performance metrics, feature importance, and confusion matrices.

---

## Features

### 1. 🥗 Food Health Scanner
- **Search or Manual Entry**: Search existing food products from the dataset or manually type in nutrient values (calories, fat, sugar, protein, salt, etc.).
- **Nutri-Score Rating**: Predicts the food grade from **A (Best)** to **E (Worst)**.
- **Explainable Results**: Explains the reason for the score (e.g., high sugar, high saturated fat, low fiber).
- **Additive & Ingredient Check**: Detects common preservatives, artificial sweeteners, and E-number additives.
- **Healthy Recommendations**: Suggests healthier alternative products with a similar calorie profile.
- **Input Validation**: Server-side validation for all manual nutrition inputs.

### 2. 🔬 Processed Food Predictor
- Uses an ensemble of **Logistic Regression** and **Decision Tree** models.
- Predicts whether a product is **Natural / Minimally Processed** or **Ultra-Processed**.
- Displays confidence percentages, model feature importance, and nutritional red flags.
- Weighted ensemble prediction (60% LR + 40% DT).
- Input validation with clear error messages.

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
- Robust error handling for CSV uploads.

### 5. 🧭 Data Explorer
- Filter products by Nutri-Score grade, processing level, and energy content.
- Interactive violin plots for sugar and protein distributions.
- Correlation heatmap of nutritional features.
- Scatter matrix for pairwise nutrient relationships.
- Paginated data table with sortable columns.

### 6. 🤖 Model Insights
- Feature importance visualization for the Random Forest model.
- Confusion matrix for model evaluation.
- Classification report with precision, recall, and F1-score per grade.
- Prediction agreement scatter plot.
- Model configuration details.

---

## Tech Stack

- **Backend**: Python 3.10+, Flask
- **Machine Learning**: Scikit-Learn (Random Forest, Logistic Regression, Decision Tree)
- **Time-Series Analysis**: Statsmodels (ARIMA)
- **Data Manipulation**: Pandas, NumPy
- **Visualizations**: Plotly (Interactive Web Charts)
- **Frontend**: HTML5, CSS3, Jinja2 Templates
- **Testing**: pytest, pytest-cov
- **Code Quality**: black, flake8, mypy
- **CI/CD**: GitHub Actions
- **Containerization**: Docker

---

## Project Structure

```text
Smart-Nutrition-and-Health-Prediction-System/
├── app.py                   # Main Flask application, routes, and ML models
├── config.py                # Configuration management
├── cleaned_food_data.csv    # Food nutrition dataset (not in repo - add your own)
├── dataset.csv              # Sample 15-day calorie and weight log for forecasting
├── requirements.txt         # Required Python packages
├── README.md                # Project documentation
├── .env.example             # Environment variables template
├── .gitignore               # Git ignore rules
├── Dockerfile               # Docker configuration
├── .dockerignore            # Docker ignore rules
├── .github/workflows/       # CI/CD pipelines
├── tests/                   # Unit and integration tests
│   ├── conftest.py          # Pytest fixtures
│   ├── test_routes.py       # Route tests
│   └── test_helpers.py      # Helper function tests
└── templates/               # HTML web pages (Jinja2)
    ├── base.html            # Base layout with sidebar navigation
    ├── index.html           # Food health scanner (search & manual input)
    ├── dashboard.html       # Dataset insights and Plotly charts
    ├── explorer.html        # Data explorer with filters
    ├── model.html           # Model insights and metrics
    ├── prediction.html      # Processed food prediction page
    └── forecast.html        # Weight forecasting page
```

---

## How to Run

### 1. Prerequisites

Make sure you have Python (version 3.10 or higher) installed on your system.

### 2. Clone the Repository

```bash
git clone https://github.com/Arjun-Sriram-001/Smart-Nutrition-and-Health-Prediction-System.git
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

### 5. Configure Environment

Copy `.env.example` to `.env` and update values:

```bash
cp .env.example .env
# Edit .env with your settings
```

### 6. Add Dataset

Place your `cleaned_food_data.csv` in the project root (required for the application to work).

### 7. Run the Application

```bash
python app.py
```

After running the command, open your browser and go to:
```text
http://127.0.0.1:5000/
```

---

## Running with Docker

```bash
# Build the image
docker build -t smart-nutrition .

# Run the container
docker run -p 5000:5000 -v $(pwd)/cleaned_food_data.csv:/app/cleaned_food_data.csv smart-nutrition
```

---

## Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=app --cov=config --cov-report=html

# Run linting
flake8 app.py config.py
black --check app.py config.py
mypy app.py config.py
```

---

## CI/CD Pipeline

The project includes a GitHub Actions workflow (`.github/workflows/ci.yml`) that:
- Runs on every push and pull request to `main` and `dev` branches
- Tests against Python 3.10, 3.11, and 3.12
- Runs linting (flake8), type checking (mypy), and formatting checks (black)
- Executes unit tests with coverage reporting
- Builds and tests the Docker image
- Deploys to staging (dev branch) and production (main branch)

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET, POST | Food Health Scanner |
| `/insights` | GET | Dataset Insights Dashboard |
| `/explorer` | GET | Data Explorer with filters |
| `/model` | GET | Model Insights and Metrics |
| `/prediction` | GET, POST | Processed Food Predictor |
| `/forecast` | GET, POST | Weight Forecast |
| `/health` | GET | Health check endpoint |

---

## Configuration

Key configuration options in `config.py` or via environment variables:

| Variable | Description | Default |
|----------|-------------|---------|
| `SECRET_KEY` | Flask secret key | Required in production |
| `FLASK_DEBUG` | Enable debug mode | `False` |
| `DATA_PATH` | Path to food dataset | `cleaned_food_data.csv` |
| `MODEL_CACHE_DIR` | Model cache directory | `model_cache` |
| `ARIMA_ORDER` | ARIMA (p,d,q) parameters | `(3,1,1)` |
| `FORECAST_STEPS` | Days to forecast | `7` |

---

## How to Test the Features

1. **Food Scanner (`/`)**: Select any product from the dropdown (e.g., cereals, juices) or enter nutrition values manually and click **Analyze**.
2. **Processed Food Classifier (`/prediction`)**: Enter values for fat, sugar, protein, and additives to test if the model classifies the food as processed or natural.
3. **Weight Forecast (`/forecast`)**: Click **Choose File**, upload the included `dataset.csv` file, and click **Upload & Predict** to see the 7-day ARIMA weight forecast.
4. **Insights (`/insights`)**: View overall dataset charts and nutrient breakdowns.
5. **Explorer (`/explorer`)**: Filter and explore the dataset with interactive visualizations.
6. **Model Insights (`/model`)**: View detailed model performance metrics and feature importance.

---

## Notes

- When the application starts, it loads and trains the models on `cleaned_food_data.csv` once in memory. This initial startup may take a few seconds.
- Models are cached to disk (`model_cache/models.pkl`) for faster subsequent startups.
- The `dataset.csv` file included in the root directory can be used directly as a sample upload for the Weight Forecast feature.
- For production deployment, ensure `SECRET_KEY` is set to a strong random value in `.env`.
- The application requires a valid `cleaned_food_data.csv` file with the expected columns.

---

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## License

This project is licensed under the MIT License - see the LICENSE file for details.