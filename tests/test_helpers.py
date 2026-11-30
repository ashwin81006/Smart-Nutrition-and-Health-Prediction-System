import pytest
import pandas as pd
import numpy as np
from app import parse_ingredients, detect_additives_in_text, explain_prediction, risk_level, additive_risk, color_for_grade, validate_nutrition_input


class TestParseIngredients:
    def test_parse_ingredients_normal(self):
        text = "sugar, flour, palm oil, salt"
        result = parse_ingredients(text)
        assert result == ['sugar', 'flour', 'palm oil', 'salt']

    def test_parse_ingredients_with_semicolon(self):
        text = "sugar; flour; palm oil"
        result = parse_ingredients(text)
        assert result == ['sugar', 'flour', 'palm oil']

    def test_parse_ingredients_empty(self):
        assert parse_ingredients("") == []
        assert parse_ingredients(None) == []
        assert parse_ingredients(np.nan) == []

    def test_parse_ingredients_whitespace(self):
        text = "  sugar  ,  flour  "
        result = parse_ingredients(text)
        assert result == ['sugar', 'flour']


class TestDetectAdditives:
    def test_detect_additives_e_numbers(self):
        text = "Contains E202 and E330 as preservatives"
        result = detect_additives_in_text(text)
        assert 'E202' in str(result) or 'E2' in str(result)
        assert 'E330' in str(result) or 'E3' in str(result)

    def test_detect_additives_keywords(self):
        text = "Contains preservative and artificial flavor"
        result = detect_additives_in_text(text)
        assert 'Preservative' in result
        assert 'Artificial' in result or 'Flavor' in result

    def test_detect_additives_empty(self):
        assert detect_additives_in_text("") == []
        assert detect_additives_in_text(None) == []


class TestExplainPrediction:
    def test_explain_high_sugar(self):
        row = {"sugars_100g": 35, "saturated_fat_100g": 5, "salt_100g": 1, "fiber_100g": 2, "proteins_100g": 5, "additives_n": 2, "is_processed": 0, "energy_100g": 1500, "fat_ratio": 0.3}
        reasons = explain_prediction(row, 'd')
        assert any("high sugar" in r.lower() for r in reasons)

    def test_explain_high_salt(self):
        row = {"sugars_100g": 5, "saturated_fat_100g": 5, "salt_100g": 2.0, "fiber_100g": 2, "proteins_100g": 5, "additives_n": 2, "is_processed": 0, "energy_100g": 1500, "fat_ratio": 0.3}
        reasons = explain_prediction(row, 'c')
        assert any("high salt" in r.lower() for r in reasons)

    def test_explain_good_fiber(self):
        row = {"sugars_100g": 5, "saturated_fat_100g": 2, "salt_100g": 0.5, "fiber_100g": 8, "proteins_100g": 12, "additives_n": 1, "is_processed": 0, "energy_100g": 1500, "fat_ratio": 0.2}
        reasons = explain_prediction(row, 'a')
        assert any("fiber" in r.lower() for r in reasons)
        assert any("protein" in r.lower() for r in reasons)

    def test_explain_balanced(self):
        row = {"sugars_100g": 5, "saturated_fat_100g": 2, "salt_100g": 0.5, "fiber_100g": 3, "proteins_100g": 8, "additives_n": 1, "is_processed": 0, "energy_100g": 1500, "fat_ratio": 0.2}
        reasons = explain_prediction(row, 'b')
        assert any("well-balanced" in r.lower() for r in reasons)


class TestRiskLevel:
    def test_risk_levels(self):
        assert risk_level('a') == "Very Low"
        assert risk_level('b') == "Low"
        assert risk_level('c') == "Moderate"
        assert risk_level('d') == "High"
        assert risk_level('e') == "Very High"
        assert risk_level('x') == "Unknown"


class TestAdditiveRisk:
    def test_additive_risk_levels(self):
        assert additive_risk(0) == "None"
        assert additive_risk(1) == "Low"
        assert additive_risk(2) == "Low"
        assert additive_risk(3) == "Moderate"
        assert additive_risk(5) == "Moderate"
        assert additive_risk(6) == "High"


class TestColorForGrade:
    def test_colors(self):
        assert color_for_grade('a') == "#22c55e"
        assert color_for_grade('b') == "#84cc16"
        assert color_for_grade('c') == "#eab308"
        assert color_for_grade('d') == "#f97316"
        assert color_for_grade('e') == "#ef4444"
        assert color_for_grade('x') == "#94a3b8"


class TestValidateNutritionInput:
    def test_valid_input(self):
        form_data = {
            'energy': '1500', 'fat': '10', 'sat_fat': '3',
            'carbs': '50', 'sugars': '10', 'fiber': '5',
            'protein': '8', 'salt': '1', 'additives_n': '2'
        }
        is_valid, error, validated = validate_nutrition_input(form_data)
        assert is_valid is True
        assert error == ""
        assert validated['energy'] == 1500

    def test_missing_field(self):
        form_data = {'energy': '1500', 'fat': '10'}
        is_valid, error, validated = validate_nutrition_input(form_data)
        assert is_valid is False
        assert "Missing required field" in error

    def test_negative_value(self):
        form_data = {
            'energy': '-100', 'fat': '10', 'sat_fat': '3',
            'carbs': '50', 'sugars': '10', 'fiber': '5',
            'protein': '8', 'salt': '1', 'additives_n': '2'
        }
        is_valid, error, validated = validate_nutrition_input(form_data)
        assert is_valid is False
        assert "cannot be negative" in error

    def test_invalid_number(self):
        form_data = {
            'energy': 'abc', 'fat': '10', 'sat_fat': '3',
            'carbs': '50', 'sugars': '10', 'fiber': '5',
            'protein': '8', 'salt': '1', 'additives_n': '2'
        }
        is_valid, error, validated = validate_nutrition_input(form_data)
        assert is_valid is False
        assert "Invalid value" in error

    def test_value_too_high(self):
        form_data = {
            'energy': '6000', 'fat': '10', 'sat_fat': '3',
            'carbs': '50', 'sugars': '10', 'fiber': '5',
            'protein': '8', 'salt': '1', 'additives_n': '2'
        }
        is_valid, error, validated = validate_nutrition_input(form_data)
        assert is_valid is False
        assert "too high" in error