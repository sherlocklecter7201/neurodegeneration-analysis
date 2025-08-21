"""
Initial Configuration for Neurodegeneration Study
Update these parameters based on your specific requirements
"""

import os
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent

# Dataset configuration - UPDATE THESE WITH YOUR DATASETS
GEO_DATASETS = {
    'GSE63412': {
        'description': 'Alzheimer disease brain tissue expression',
        'organism': 'Homo sapiens',
        'tissue': 'brain',
        'expected_samples': 100  # Approximate, update after download
    },
    'GSE110298': {
        'description': 'Parkinson disease brain expression analysis', 
        'organism': 'Homo sapiens',
        'tissue': 'brain',
        'expected_samples': 150
    },
    'GSE205907': {
        'description': 'Neurodegeneration multi-region analysis',
        'organism': 'Homo sapiens', 
        'tissue': 'brain',
        'expected_samples': 200
    }
}

# Analysis parameters
ANALYSIS_CONFIG = {
    'target_variable': 'diagnosis',
    'test_size': 0.2,
    'random_state': 42,
    'cv_folds': 5,
    'feature_selection_method': 'mutual_info',
    'n_features_to_select': 1000
}

# Output directories
OUTPUT_DIRS = {
    'figures': PROJECT_ROOT / 'results' / 'figures',
    'models': PROJECT_ROOT / 'results' / 'models', 
    'reports': PROJECT_ROOT / 'results' / 'reports',
    'tables': PROJECT_ROOT / 'results' / 'tables'
}

# Preprocessing parameters
PREPROCESSING_CONFIG = {
    'normalization_method': 'quantile',
    'batch_correction': True,
    'filter_low_expression': True,
    'log_transform': True,
    'missing_value_threshold': 0.1
}

# Model configuration
MODEL_CONFIG = {
    'algorithms': ['random_forest', 'xgboost', 'svm', 'logistic_regression'],
    'hyperparameter_optimization': True,
    'cross_dataset_validation': True,
    'ensemble_modeling': True
}