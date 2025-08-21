# Configuration File for Neurodegeneration Analysis Workflow
# Update these settings based on your specific datasets and requirements

import os
from pathlib import Path

# =============================================================================
# DATASET CONFIGURATION
# =============================================================================

# Base directory containing your datasets
DATA_DIR = "data/"

# Dataset file paths - UPDATE THESE WITH YOUR ACTUAL PATHS
DATASET_CONFIGS = {
    'primary_dataset': {
        'file_path': 'data/primary_neurodegeneration_data.csv',
        'type': 'csv',
        'description': 'Main neurodegeneration dataset with clinical features'
    },
    'genomic_dataset': {
        'file_path': 'data/genomic_expression_data.csv', 
        'type': 'csv',
        'description': 'Gene expression data from neurodegeneration samples'
    },
    'latest_dataset_1': {
        'file_path': 'data/latest_cognitive_assessment.csv',
        'type': 'csv', 
        'description': 'Recent cognitive assessment data'
    },
    'latest_dataset_2': {
        'file_path': 'data/latest_biomarker_data.csv',
        'type': 'csv',
        'description': 'Recent biomarker measurements'
    }
}

# =============================================================================
# DATA PREPROCESSING CONFIGURATION
# =============================================================================

# Target variable configuration
TARGET_CONFIG = {
    'column_name': 'diagnosis',  # Name of your target column
    'mapping': {
        # Map string labels to numeric if needed
        'control': 0,
        'mild_cognitive_impairment': 1,
        'alzheimer': 2,
        'parkinson': 3
    }
}

# Columns to drop during preprocessing
COLUMNS_TO_DROP = [
    'patient_id',
    'sample_id', 
    'collection_date',
    'batch_id',
    # Add any other identifier or non-informative columns
]

# Missing value handling strategy
MISSING_VALUE_STRATEGY = 'fill_median'  # Options: 'drop', 'fill_mean', 'fill_median'

# =============================================================================
# FEATURE SELECTION CONFIGURATION
# =============================================================================

FEATURE_SELECTION_CONFIG = {
    'method': 'mutual_info',  # Options: 'mutual_info', 'f_classif'
    'k_features': 200,  # Number of top features to select
    'variance_threshold': 0.01  # Minimum variance threshold
}

# =============================================================================
# MODEL TRAINING CONFIGURATION
# =============================================================================

# Train-test split parameters
TRAIN_TEST_CONFIG = {
    'test_size': 0.2,
    'random_state': 42,
    'stratify': True
}

# Cross-validation settings
CV_CONFIG = {
    'cv_folds': 5,
    'scoring_metric': 'accuracy',  # Options: 'accuracy', 'f1_macro', 'roc_auc'
    'random_state': 42
}

# Model hyperparameter grids for GridSearchCV (optional)
HYPERPARAMETER_GRIDS = {
    'Random Forest': {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5, 10]
    },
    'SVM': {
        'C': [0.1, 1, 10],
        'gamma': ['scale', 'auto', 0.001, 0.01]
    },
    'Logistic Regression': {
        'C': [0.1, 1, 10, 100],
        'penalty': ['l1', 'l2'],
        'solver': ['liblinear', 'lbfgs']
    }
}

# =============================================================================
# VISUALIZATION CONFIGURATION  
# =============================================================================

PLOT_CONFIG = {
    'save_plots': True,
    'plot_format': 'png',
    'dpi': 300,
    'figsize': (12, 8),
    'color_palette': 'tab10',
    'style': 'whitegrid'
}

# =============================================================================
# OUTPUT CONFIGURATION
# =============================================================================

OUTPUT_CONFIG = {
    'results_dir': 'results/',
    'plots_dir': 'results/plots/',
    'models_dir': 'results/models/',
    'reports_dir': 'results/reports/',
    'timestamp_suffix': True
}

# =============================================================================
# INTEGRATION STRATEGY CONFIGURATION
# =============================================================================

INTEGRATION_CONFIG = {
    'method': 'concatenate',  # Options: 'concatenate', 'merge', 'feature_union'
    'common_features': [
        # Specify common features across datasets if using 'feature_union'
        'age', 'gender', 'education_years', 'mmse_score'
    ],
    'merge_key': 'patient_id',  # Key for merging datasets if using 'merge'
    'handle_duplicates': 'average'  # Options: 'average', 'drop', 'keep_last'
}

# =============================================================================
# ADVANCED ANALYSIS OPTIONS
# =============================================================================

ADVANCED_CONFIG = {
    'perform_pca': True,
    'perform_tsne': True, 
    'perform_umap': True,
    'feature_importance_analysis': True,
    'cross_dataset_validation': True,
    'ensemble_modeling': True,
    'statistical_tests': True
}

# =============================================================================
# VALIDATION CONFIGURATION
# =============================================================================

VALIDATION_CONFIG = {
    'cross_dataset_validation': True,  # Test models across different datasets
    'temporal_validation': False,  # If you have temporal data
    'bootstrap_iterations': 1000,
    'confidence_interval': 0.95
}

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def create_output_directories():
    """Create necessary output directories"""
    for dir_path in OUTPUT_CONFIG.values():
        if isinstance(dir_path, str) and dir_path.endswith('/'):
            Path(dir_path).mkdir(parents=True, exist_ok=True)

def validate_dataset_paths():
    """Validate that all dataset paths exist"""
    missing_files = []
    for dataset_name, config in DATASET_CONFIGS.items():
        if not os.path.exists(config['file_path']):
            missing_files.append(f"{dataset_name}: {config['file_path']}")
    
    if missing_files:
        print("⚠️  Missing dataset files:")
        for file in missing_files:
            print(f"   - {file}")
        return False
    return True

def get_dataset_info():
    """Print information about configured datasets"""
    print("📁 CONFIGURED DATASETS")
    print("-" * 40)
    for dataset_name, config in DATASET_CONFIGS.items():
        exists = "✓" if os.path.exists(config['file_path']) else "✗"
        print(f"{exists} {dataset_name}:")
        print(f"   Path: {config['file_path']}")
        print(f"   Type: {config['type']}")
        print(f"   Description: {config['description']}")
        print()

# =============================================================================
# QUICK START EXAMPLE
# =============================================================================

def quick_start_example():
    """
    Example of how to use the configuration with the main workflow
    """
    print("""
    QUICK START EXAMPLE:
    
    # Import the workflow and configuration
    from neurodegeneration_workflow import NeuroDatasetIntegrator
    import config as cfg
    
    # Initialize integrator
    integrator = NeuroDatasetIntegrator()
    
    # Load datasets using configuration
    for dataset_name, dataset_config in cfg.DATASET_CONFIGS.items():
        integrator.load_dataset(
            dataset_name=dataset_name,
            file_path=dataset_config['file_path'],
            dataset_type=dataset_config['type']
        )
    
    # Preprocess datasets
    for dataset_name in integrator.datasets.keys():
        integrator.preprocess_dataset(
            dataset_name=dataset_name,
            target_column=cfg.TARGET_CONFIG['column_name'],
            drop_columns=cfg.COLUMNS_TO_DROP,
            handle_missing=cfg.MISSING_VALUE_STRATEGY
        )
    
    # Integrate datasets
    integrator.integrate_datasets(
        integration_method=cfg.INTEGRATION_CONFIG['method'],
        target_column=cfg.TARGET_CONFIG['column_name']
    )
    
    # Perform analysis
    integrator.perform_eda(save_plots=cfg.PLOT_CONFIG['save_plots'])
    integrator.feature_selection(**cfg.FEATURE_SELECTION_CONFIG)
    integrator.train_models(**cfg.TRAIN_TEST_CONFIG)
    integrator.evaluate_models(save_plots=cfg.PLOT_CONFIG['save_plots'])
    integrator.generate_report()
    """)

if __name__ == "__main__":
    print("🔧 NEURODEGENERATION ANALYSIS CONFIGURATION")
    print("=" * 50)
    
    # Display dataset information
    get_dataset_info()
    
    # Validate paths
    print("🔍 VALIDATING DATASET PATHS...")
    if validate_dataset_paths():
        print("✅ All dataset paths are valid!")
    else:
        print("❌ Some dataset paths need to be updated.")
    
    # Create output directories
    print("\n📁 CREATING OUTPUT DIRECTORIES...")
    create_output_directories()
    print("✅ Output directories created/verified.")
    
    # Show quick start example
    quick_start_example()