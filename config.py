import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-change-in-production")
    DEBUG = os.environ.get("FLASK_DEBUG", "False").lower() == "true"

    DATA_PATH = os.environ.get("DATA_PATH", "cleaned_food_data.csv")
    SAMPLE_DATA_PATH = os.environ.get("SAMPLE_DATA_PATH", "dataset.csv")

    MODEL_CACHE_DIR = os.environ.get("MODEL_CACHE_DIR", "model_cache")

    NUTRI_SCORE_MODEL_PARAMS = {
        "n_estimators": 150,
        "max_depth": 18,
        "min_samples_leaf": 4,
        "class_weight": "balanced",
        "random_state": 42,
        "n_jobs": -1,
    }

    PROCESSED_LR_PARAMS = {"max_iter": 500, "class_weight": "balanced", "C": 0.5, "random_state": 42}

    PROCESSED_DT_PARAMS = {"max_depth": 5, "class_weight": "balanced", "random_state": 42}

    ARIMA_ORDER = (3, 1, 1)
    FORECAST_STEPS = 7

    TEST_SIZE = 0.2
    RANDOM_STATE = 42


class DevelopmentConfig(Config):
    DEBUG = True


class ProductionConfig(Config):
    DEBUG = False


class TestingConfig(Config):
    TESTING = True
    DEBUG = True
    DATA_PATH = "test_data.csv"


config = {
    "development": DevelopmentConfig,
    "production": ProductionConfig,
    "testing": TestingConfig,
    "default": DevelopmentConfig,
}
