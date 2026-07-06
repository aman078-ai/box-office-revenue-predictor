import os
import unittest
import pandas as pd
import numpy as np
import json
import joblib
import sys

# Add the src folder to path so we can import modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.train import parse_json_col, preprocess_data

class TestPipeline(unittest.TestCase):
    
    def test_parse_json_col(self):
        # Test valid string-list JSON
        val = '[{"id": 28, "name": "Action"}]'
        parsed = parse_json_col(val)
        self.assertIsInstance(parsed, list)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]['name'], 'Action')
        
        # Test empty/None/invalid
        self.assertEqual(parse_json_col(np.nan), [])
        self.assertEqual(parse_json_col("invalid json content"), [])
        
    def test_preprocess_data(self):
        # Create a tiny mock dataframe resembling raw tmdb 5000 structure
        mock_data = {
            'budget': [10000000, 20000000],
            'revenue': [50000000, 80000000],
            'genres': [
                '[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}]',
                '[{"id": 18, "name": "Drama"}]'
            ],
            'production_companies': [
                '[{"name": "Universal Pictures"}]',
                '[{"name": "Warner Bros."}, {"name": "Legendary"}]'
            ],
            'production_countries': [
                '[{"iso_3166_1": "US", "name": "United States"}]',
                '[{"iso_3166_1": "GB", "name": "United Kingdom"}]'
            ],
            'spoken_languages': [
                '[{"iso_639_1": "en", "name": "English"}]',
                '[{"iso_639_1": "en", "name": "English"}]'
            ],
            'homepage': ['http://mock.com', np.nan],
            'original_language': ['en', 'fr'],
            'release_date': ['2026-06-30', '2026-12-25'],
            'runtime': [120, 90],
            'popularity': [15.5, 30.2],
            'vote_average': [7.2, 6.8],
            'vote_count': [500, 1200]
        }
        df_raw = pd.DataFrame(mock_data)
        
        # Preprocess
        df_clean = preprocess_data(df_raw)
        
        # Verify columns exist
        self.assertIn('is_holiday_season', df_clean.columns)
        self.assertIn('is_weekend_release', df_clean.columns)
        self.assertIn('budget_runtime_ratio', df_clean.columns)
        self.assertIn('genre_Action', df_clean.columns)
        
        # Verify calculations
        # Movie 1 release: 2026-06-30 (Tuesday -> month 6)
        self.assertEqual(df_clean.loc[0, 'is_holiday_season'], 1)  # June is holiday season in our rule
        self.assertEqual(df_clean.loc[0, 'is_weekend_release'], 0)  # Tuesday is weekday
        self.assertAlmostEqual(df_clean.loc[0, 'budget_runtime_ratio'], 10000000 / 120)
        
        # Movie 2 release: 2026-12-25 (Friday -> month 12)
        self.assertEqual(df_clean.loc[1, 'is_holiday_season'], 1)  # December is holiday season
        self.assertEqual(df_clean.loc[1, 'is_weekend_release'], 1)  # Friday is weekend
        
    def test_model_assets(self):
        assets_path = os.path.join(os.path.dirname(__file__), "..", "models", "model_assets.joblib")
        self.assertTrue(os.path.exists(assets_path), "model_assets.joblib does not exist")
        
        # Load and test structure
        assets = joblib.load(assets_path)
        expected_keys = [
            'pre_release_model', 'post_release_model', 'pre_release_features',
            'post_release_features', 'genre_list', 'metrics',
            'feature_importances_pre', 'feature_importances_post', 'medians'
        ]
        for key in expected_keys:
            self.assertIn(key, assets)
            
    def test_metrics_report(self):
        report_path = os.path.join(os.path.dirname(__file__), "..", "models", "metrics_report.json")
        self.assertTrue(os.path.exists(report_path), "metrics_report.json does not exist")
        
        with open(report_path, 'r') as f:
            data = json.load(f)
            
        self.assertIn('pre_release', data)
        self.assertIn('post_release', data)
        self.assertIn('model_name', data['pre_release'])
        self.assertIn('r2', data['pre_release'])
        self.assertIn('mae', data['pre_release'])

if __name__ == '__main__':
    unittest.main()
