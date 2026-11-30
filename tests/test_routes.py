import pytest


class TestHealthCheck:
    def test_health_endpoint(self, client):
        response = client.get('/health')
        assert response.status_code == 200
        data = response.get_json()
        assert data['status'] == 'healthy'
        assert 'models_loaded' in data
        assert 'data_loaded' in data


class TestIndexRoute:
    def test_index_get(self, client):
        response = client.get('/')
        assert response.status_code == 200
        assert b'Food Health Scanner' in response.data

    def test_index_search_valid_product(self, client):
        response = client.post('/', data={'search_product': '1', 'product_name': 'Test Product'})
        assert response.status_code == 200

    def test_index_search_empty(self, client):
        response = client.post('/', data={'search_product': '1', 'product_name': ''})
        assert response.status_code == 200


class TestInsightsRoute:
    def test_insights_get(self, client):
        response = client.get('/insights')
        assert response.status_code == 200
        assert b'Nutrition Intelligence Dashboard' in response.data


class TestExplorerRoute:
    def test_explorer_get(self, client):
        response = client.get('/explorer')
        assert response.status_code == 200
        assert b'Data Explorer' in response.data

    def test_explorer_with_filters(self, client):
        response = client.get('/explorer?grades=A&grades=B&processed=Natural&max_energy=2000')
        assert response.status_code == 200


class TestForecastRoute:
    def test_forecast_get(self, client):
        response = client.get('/forecast')
        assert response.status_code == 200
        assert b'Future Health Prediction' in response.data


class TestModelRoute:
    def test_model_get(self, client):
        response = client.get('/model')
        assert response.status_code == 200
        assert b'Model Insights' in response.data


class TestPredictionRoute:
    def test_prediction_get(self, client):
        response = client.get('/prediction')
        assert response.status_code == 200
        assert b'Processed Food Predictor' in response.data

    def test_prediction_post_valid(self, client):
        data = {
            'energy': '1500',
            'fat': '10',
            'sat_fat': '3',
            'carbs': '50',
            'sugars': '10',
            'fiber': '5',
            'protein': '8',
            'salt': '1',
            'additives_n': '2'
        }
        response = client.post('/prediction', data=data)
        assert response.status_code == 200

    def test_prediction_post_invalid_negative(self, client):
        data = {
            'energy': '-100',
            'fat': '10',
            'sat_fat': '3',
            'carbs': '50',
            'sugars': '10',
            'fiber': '5',
            'protein': '8',
            'salt': '1',
            'additives_n': '2'
        }
        response = client.post('/prediction', data=data)
        assert response.status_code == 200

    def test_prediction_post_missing_field(self, client):
        data = {
            'energy': '1500',
            'fat': '10',
        }
        response = client.post('/prediction', data=data)
        assert response.status_code == 200