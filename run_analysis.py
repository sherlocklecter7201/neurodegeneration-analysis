#!/usr/bin/env python3
"""
Execute Neurodegeneration Analysis with Latest Dataset Integration
This script runs the complete workflow with the last 2 datasets integrated
"""

import sys
import os
from datetime import datetime
import pandas as pd
import numpy as np

# Import the workflow and configuration
from neurodegeneration_workflow import NeuroDatasetIntegrator
import config as cfg

def setup_logging():
    """Setup logging for the analysis"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = f"results/analysis_log_{timestamp}.txt"
    
    # Create results directory if it doesn't exist
    os.makedirs("results", exist_ok=True)
    
    class Logger:
        def __init__(self, filename):
            self.terminal = sys.stdout
            self.log = open(filename, "w")

        def write(self, message):
            self.terminal.write(message)
            self.log.write(message)
            self.log.flush()

        def flush(self):
            self.terminal.flush()
            self.log.flush()

    sys.stdout = Logger(log_file)
    return log_file

def validate_environment():
    """Validate that the environment is ready for analysis"""
    print("🔍 VALIDATING ENVIRONMENT")
    print("-" * 40)
    
    # Check required directories
    required_dirs = ['results', 'results/plots', 'results/models', 'results/reports']
    for dir_path in required_dirs:
        os.makedirs(dir_path, exist_ok=True)
        print(f"✓ Directory: {dir_path}")
    
    # Check dataset paths
    missing_datasets = []
    for dataset_name, dataset_config in cfg.DATASET_CONFIGS.items():
        if not os.path.exists(dataset_config['file_path']):
            missing_datasets.append(f"{dataset_name}: {dataset_config['file_path']}")
    
    if missing_datasets:
        print("\n⚠️  WARNING: Missing dataset files:")
        for dataset in missing_datasets:
            print(f"   - {dataset}")
        print("\nPlease update the paths in config.py or place the files in the specified locations.")
        return False
    else:
        print("\n✅ All dataset files found!")
    
    return True

def run_complete_workflow():
    """Execute the complete neurodegeneration analysis workflow"""
    
    print("🧠 STARTING COMPLETE NEURODEGENERATION ANALYSIS")
    print("=" * 60)
    print(f"Analysis started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Initialize the integrator
    integrator = NeuroDatasetIntegrator()
    
    try:
        # STEP 1: Load all datasets including the latest 2
        print("📁 STEP 1: LOADING DATASETS")
        print("-" * 40)
        
        for dataset_name, dataset_config in cfg.DATASET_CONFIGS.items():
            print(f"Loading {dataset_name}...")
            integrator.load_dataset(
                dataset_name=dataset_name,
                file_path=dataset_config['file_path'],
                dataset_type=dataset_config['type']
            )
        
        print(f"\n✅ Successfully loaded {len(integrator.datasets)} datasets!")
        
        # STEP 2: Preprocess all datasets
        print("\n🔄 STEP 2: PREPROCESSING DATASETS")
        print("-" * 40)
        
        for dataset_name in integrator.datasets.keys():
            print(f"Preprocessing {dataset_name}...")
            integrator.preprocess_dataset(
                dataset_name=dataset_name,
                target_column=cfg.TARGET_CONFIG['column_name'],
                drop_columns=cfg.COLUMNS_TO_DROP,
                handle_missing=cfg.MISSING_VALUE_STRATEGY,
                encode_categorical=True
            )
        
        print("✅ Preprocessing complete!")
        
        # STEP 3: Integrate all datasets (including the latest 2)
        print("\n🔗 STEP 3: INTEGRATING DATASETS")
        print("-" * 40)
        
        integrator.integrate_datasets(
            common_features=cfg.INTEGRATION_CONFIG.get('common_features'),
            integration_method=cfg.INTEGRATION_CONFIG['method'],
            target_column=cfg.TARGET_CONFIG['column_name']
        )
        
        print("✅ Dataset integration complete!")
        
        # STEP 4: Comprehensive Exploratory Data Analysis
        print("\n📊 STEP 4: EXPLORATORY DATA ANALYSIS")
        print("-" * 40)
        
        integrator.perform_eda(
            save_plots=cfg.PLOT_CONFIG['save_plots'],
            plot_prefix='integrated_neurodegeneration'
        )
        
        print("✅ EDA complete!")
        
        # STEP 5: Feature Selection
        print("\n🎯 STEP 5: FEATURE SELECTION")
        print("-" * 40)
        
        feature_scores = integrator.feature_selection(
            method=cfg.FEATURE_SELECTION_CONFIG['method'],
            k_features=cfg.FEATURE_SELECTION_CONFIG['k_features']
        )
        
        # Save feature scores
        if feature_scores is not None:
            feature_scores.to_csv('results/selected_features.csv', index=False)
            print("✅ Feature selection complete! Scores saved to results/selected_features.csv")
        
        # STEP 6: Dimensionality Reduction Analysis
        print("\n📉 STEP 6: DIMENSIONALITY REDUCTION")
        print("-" * 40)
        
        methods = []
        if cfg.ADVANCED_CONFIG['perform_pca']:
            methods.append('pca')
        if cfg.ADVANCED_CONFIG['perform_tsne']:
            methods.append('tsne')
        if cfg.ADVANCED_CONFIG['perform_umap']:
            methods.append('umap')
        
        if methods:
            integrator.dimensionality_reduction(
                methods=methods,
                save_plots=cfg.PLOT_CONFIG['save_plots']
            )
            print("✅ Dimensionality reduction complete!")
        
        # STEP 7: Model Training and Comparison
        print("\n🤖 STEP 7: MODEL TRAINING")
        print("-" * 40)
        
        comparison_df = integrator.train_models(
            test_size=cfg.TRAIN_TEST_CONFIG['test_size'],
            random_state=cfg.TRAIN_TEST_CONFIG['random_state']
        )
        
        # Save model comparison results
        comparison_df.to_csv('results/model_comparison.csv', index=False)
        print("✅ Model training complete! Results saved to results/model_comparison.csv")
        
        # STEP 8: Comprehensive Model Evaluation
        print("\n📈 STEP 8: MODEL EVALUATION")
        print("-" * 40)
        
        integrator.evaluate_models(save_plots=cfg.PLOT_CONFIG['save_plots'])
        print("✅ Model evaluation complete!")
        
        # STEP 9: Cross-Dataset Validation (if enabled)
        if cfg.VALIDATION_CONFIG['cross_dataset_validation']:
            print("\n🔄 STEP 9: CROSS-DATASET VALIDATION")
            print("-" * 40)
            perform_cross_dataset_validation(integrator)
        
        # STEP 10: Generate Comprehensive Report
        print("\n📄 STEP 10: GENERATING FINAL REPORT")
        print("-" * 40)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = f'results/neurodegeneration_analysis_report_{timestamp}.txt'
        
        report = integrator.generate_report(output_file=report_file)
        print(f"✅ Comprehensive report generated: {report_file}")
        
        # Generate executive summary
        generate_executive_summary(integrator, comparison_df, timestamp)
        
        print("\n🎉 ANALYSIS COMPLETE!")
        print("=" * 60)
        print("📁 Check the 'results' directory for all outputs:")
        print("   - Plots and visualizations in results/plots/")
        print("   - Model comparison results in results/model_comparison.csv") 
        print("   - Selected features in results/selected_features.csv")
        print(f"   - Comprehensive report: {report_file}")
        print(f"   - Executive summary: results/executive_summary_{timestamp}.md")
        
        return integrator, comparison_df
        
    except Exception as e:
        print(f"\n❌ ERROR DURING ANALYSIS: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, None

def perform_cross_dataset_validation(integrator):
    """Perform validation across different datasets"""
    print("Running cross-dataset validation...")
    
    if len(integrator.datasets) < 2:
        print("Need at least 2 datasets for cross-dataset validation")
        return
    
    # This is a placeholder for cross-dataset validation
    # You would implement specific validation logic here
    print("Cross-dataset validation would be implemented here based on your specific requirements")

def generate_executive_summary(integrator, comparison_df, timestamp):
    """Generate an executive summary of the analysis"""
    
    summary_file = f'results/executive_summary_{timestamp}.md'
    
    with open(summary_file, 'w') as f:
        f.write("# Neurodegeneration Analysis - Executive Summary\n\n")
        f.write(f"**Analysis Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # Dataset information
        f.write("## Dataset Overview\n\n")
        f.write(f"- **Total Datasets Integrated:** {len(integrator.datasets)}\n")
        
        if integrator.integrated_data is not None:
            f.write(f"- **Total Samples:** {integrator.integrated_data.shape[0]:,}\n")
            f.write(f"- **Total Features:** {integrator.integrated_data.shape[1]:,}\n")
        
        if integrator.features is not None:
            f.write(f"- **Selected Features:** {integrator.features.shape[1]:,}\n")
        
        # Model performance
        if not comparison_df.empty:
            f.write("\n## Model Performance Summary\n\n")
            best_model = comparison_df.iloc[0]
            f.write(f"- **Best Performing Model:** {best_model['Model']}\n")
            f.write(f"- **Test Accuracy:** {best_model['Test_Accuracy']:.4f}\n")
            f.write(f"- **Cross-Validation Score:** {best_model['CV_Mean']:.4f} (±{best_model['CV_Std']:.4f})\n\n")
            
            f.write("### All Model Results\n\n")
            f.write("| Model | Test Accuracy | CV Score | CV Std |\n")
            f.write("|-------|---------------|----------|--------|\n")
            for _, row in comparison_df.iterrows():
                f.write(f"| {row['Model']} | {row['Test_Accuracy']:.4f} | {row['CV_Mean']:.4f} | {row['CV_Std']:.4f} |\n")
        
        # Key findings
        f.write("\n## Key Findings\n\n")
        f.write("- Successfully integrated multiple neurodegeneration datasets\n")
        f.write("- Performed comprehensive feature selection and dimensionality reduction\n")
        f.write("- Trained and evaluated multiple machine learning models\n")
        f.write("- Generated detailed visualizations and statistical analyses\n")
        
        f.write("\n## Next Steps\n\n")
        f.write("- Review detailed model performance in the full report\n")
        f.write("- Analyze feature importance for biological insights\n")
        f.write("- Consider ensemble methods for improved performance\n")
        f.write("- Validate findings with additional independent datasets\n")
    
    print(f"✅ Executive summary saved: {summary_file}")

def main():
    """Main execution function"""
    
    # Setup logging
    log_file = setup_logging()
    print(f"📝 Logging to: {log_file}")
    
    # Validate environment
    if not validate_environment():
        print("❌ Environment validation failed. Please check the requirements.")
        return False
    
    # Run the complete workflow
    integrator, results = run_complete_workflow()
    
    if integrator is not None:
        print(f"\n✅ Analysis completed successfully!")
        print(f"📊 Results available in the 'results' directory")
        return True
    else:
        print(f"\n❌ Analysis failed. Check the log file: {log_file}")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)