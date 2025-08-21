#!/usr/bin/env python3
"""
Enhanced Neurodegeneration Learning Analysis Workflow
Integration of Multiple Datasets with Advanced Analytics

This script provides a comprehensive workflow for integrating multiple datasets
into neurodegeneration analysis with machine learning approaches.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, UMAP
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
import warnings
warnings.filterwarnings('ignore')

class NeuroDatasetIntegrator:
    """
    A comprehensive class for integrating and analyzing multiple neurodegeneration datasets
    """
    
    def __init__(self):
        self.datasets = {}
        self.integrated_data = None
        self.features = None
        self.labels = None
        self.scaler = None
        self.models = {}
        self.results = {}
        
    def load_dataset(self, dataset_name, file_path, dataset_type='csv'):
        """
        Load individual datasets with error handling
        
        Parameters:
        -----------
        dataset_name : str
            Unique identifier for the dataset
        file_path : str
            Path to the dataset file
        dataset_type : str
            Type of file ('csv', 'excel', 'json', 'parquet')
        """
        try:
            if dataset_type == 'csv':
                data = pd.read_csv(file_path)
            elif dataset_type == 'excel':
                data = pd.read_excel(file_path)
            elif dataset_type == 'json':
                data = pd.read_json(file_path)
            elif dataset_type == 'parquet':
                data = pd.read_parquet(file_path)
            else:
                raise ValueError(f"Unsupported dataset type: {dataset_type}")
                
            self.datasets[dataset_name] = data
            print(f"✓ Successfully loaded {dataset_name}: {data.shape}")
            print(f"  Columns: {list(data.columns[:10])}{'...' if len(data.columns) > 10 else ''}")
            
        except Exception as e:
            print(f"✗ Error loading {dataset_name}: {str(e)}")
            
    def preprocess_dataset(self, dataset_name, 
                          target_column=None, 
                          drop_columns=None,
                          handle_missing='drop',
                          encode_categorical=True):
        """
        Preprocess individual datasets before integration
        
        Parameters:
        -----------
        dataset_name : str
            Name of the dataset to preprocess
        target_column : str
            Name of the target variable column
        drop_columns : list
            Columns to drop from the dataset
        handle_missing : str
            Method for handling missing values ('drop', 'fill_mean', 'fill_median')
        encode_categorical : bool
            Whether to encode categorical variables
        """
        if dataset_name not in self.datasets:
            print(f"Dataset {dataset_name} not found!")
            return
            
        data = self.datasets[dataset_name].copy()
        original_shape = data.shape
        
        # Handle missing values
        if handle_missing == 'drop':
            data = data.dropna()
        elif handle_missing == 'fill_mean':
            numeric_columns = data.select_dtypes(include=[np.number]).columns
            data[numeric_columns] = data[numeric_columns].fillna(data[numeric_columns].mean())
        elif handle_missing == 'fill_median':
            numeric_columns = data.select_dtypes(include=[np.number]).columns
            data[numeric_columns] = data[numeric_columns].fillna(data[numeric_columns].median())
            
        # Drop specified columns
        if drop_columns:
            data = data.drop(columns=[col for col in drop_columns if col in data.columns])
            
        # Encode categorical variables
        if encode_categorical:
            categorical_columns = data.select_dtypes(include=['object']).columns
            for col in categorical_columns:
                if col != target_column:
                    data[col] = pd.Categorical(data[col]).codes
                    
        # Add dataset identifier
        data['dataset_source'] = dataset_name
        
        self.datasets[dataset_name] = data
        print(f"✓ Preprocessed {dataset_name}: {original_shape} → {data.shape}")
        
    def integrate_datasets(self, 
                          common_features=None,
                          integration_method='concatenate',
                          target_column='diagnosis'):
        """
        Integrate multiple datasets into a single analysis-ready dataset
        
        Parameters:
        -----------
        common_features : list
            List of common features across datasets
        integration_method : str
            Method for integration ('concatenate', 'merge', 'feature_union')
        target_column : str
            Name of the target variable
        """
        if len(self.datasets) < 2:
            print("Need at least 2 datasets for integration!")
            return
            
        dataset_names = list(self.datasets.keys())
        print(f"Integrating datasets: {dataset_names}")
        
        if integration_method == 'concatenate':
            # Simple concatenation of datasets
            integrated = pd.concat(self.datasets.values(), ignore_index=True, sort=False)
            
        elif integration_method == 'merge':
            # Merge datasets on common identifier
            integrated = self.datasets[dataset_names[0]]
            for name in dataset_names[1:]:
                integrated = pd.merge(integrated, self.datasets[name], 
                                    how='outer', suffixes=('', f'_{name}'))
                
        elif integration_method == 'feature_union':
            # Combine features from different datasets
            if common_features:
                datasets_subset = []
                for name, data in self.datasets.items():
                    available_features = [f for f in common_features if f in data.columns]
                    datasets_subset.append(data[available_features + [target_column, 'dataset_source']])
                integrated = pd.concat(datasets_subset, ignore_index=True)
            else:
                integrated = pd.concat(self.datasets.values(), ignore_index=True, sort=False)
                
        # Handle target variable
        if target_column in integrated.columns:
            self.labels = integrated[target_column]
            self.features = integrated.drop(columns=[target_column])
        else:
            print(f"Warning: Target column '{target_column}' not found!")
            self.features = integrated
            
        self.integrated_data = integrated
        print(f"✓ Integration complete: {integrated.shape}")
        print(f"  Features shape: {self.features.shape if self.features is not None else 'N/A'}")
        print(f"  Labels shape: {self.labels.shape if self.labels is not None else 'N/A'}")
        
    def perform_eda(self, save_plots=True, plot_prefix='neurodegeneration'):
        """
        Perform comprehensive exploratory data analysis
        """
        if self.integrated_data is None:
            print("No integrated data available. Run integrate_datasets() first.")
            return
            
        print("\n" + "="*50)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*50)
        
        # Basic statistics
        print("\nDataset Overview:")
        print(f"Shape: {self.integrated_data.shape}")
        print(f"Memory usage: {self.integrated_data.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        # Missing values analysis
        missing_data = self.integrated_data.isnull().sum()
        if missing_data.any():
            print("\nMissing Values:")
            print(missing_data[missing_data > 0])
            
        # Dataset distribution
        if 'dataset_source' in self.integrated_data.columns:
            print("\nDataset Source Distribution:")
            print(self.integrated_data['dataset_source'].value_counts())
            
        # Target distribution
        if self.labels is not None:
            print("\nTarget Variable Distribution:")
            print(self.labels.value_counts())
            
        # Correlation analysis for numeric features
        numeric_features = self.features.select_dtypes(include=[np.number])
        if not numeric_features.empty and len(numeric_features.columns) > 1:
            plt.figure(figsize=(12, 10))
            correlation_matrix = numeric_features.corr()
            sns.heatmap(correlation_matrix, annot=False, cmap='coolwarm', center=0)
            plt.title('Feature Correlation Matrix')
            plt.tight_layout()
            if save_plots:
                plt.savefig(f'{plot_prefix}_correlation_matrix.png', dpi=300, bbox_inches='tight')
            plt.show()
            
        # Feature distributions by dataset source
        if 'dataset_source' in self.integrated_data.columns and len(numeric_features.columns) > 0:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            axes = axes.ravel()
            
            for i, column in enumerate(numeric_features.columns[:4]):
                if i < 4:
                    sns.boxplot(data=self.integrated_data, x='dataset_source', y=column, ax=axes[i])
                    axes[i].set_title(f'{column} by Dataset Source')
                    axes[i].tick_params(axis='x', rotation=45)
                    
            plt.tight_layout()
            if save_plots:
                plt.savefig(f'{plot_prefix}_feature_distributions.png', dpi=300, bbox_inches='tight')
            plt.show()
            
    def feature_selection(self, method='mutual_info', k_features=100):
        """
        Perform feature selection to identify most informative features
        
        Parameters:
        -----------
        method : str
            Feature selection method ('mutual_info', 'f_classif', 'variance')
        k_features : int
            Number of top features to select
        """
        if self.features is None or self.labels is None:
            print("Features and labels must be available for feature selection!")
            return
            
        # Select only numeric features for feature selection
        numeric_features = self.features.select_dtypes(include=[np.number])
        
        if numeric_features.empty:
            print("No numeric features available for selection!")
            return
            
        print(f"\nPerforming feature selection using {method}...")
        print(f"Original features: {numeric_features.shape[1]}")
        
        if method == 'mutual_info':
            selector = SelectKBest(mutual_info_classif, k=min(k_features, numeric_features.shape[1]))
        elif method == 'f_classif':
            selector = SelectKBest(f_classif, k=min(k_features, numeric_features.shape[1]))
        else:
            print(f"Unknown method: {method}")
            return
            
        # Fit selector
        selected_features = selector.fit_transform(numeric_features, self.labels)
        selected_feature_names = numeric_features.columns[selector.get_support()]
        
        # Update features
        self.features = pd.DataFrame(selected_features, columns=selected_feature_names)
        
        print(f"Selected features: {self.features.shape[1]}")
        print(f"Top 10 features: {list(selected_feature_names[:10])}")
        
        # Feature importance scores
        feature_scores = pd.DataFrame({
            'feature': selected_feature_names,
            'score': selector.scores_[selector.get_support()]
        }).sort_values('score', ascending=False)
        
        # Plot feature importance
        plt.figure(figsize=(12, 8))
        top_features = feature_scores.head(20)
        sns.barplot(data=top_features, y='feature', x='score')
        plt.title(f'Top 20 Feature Importance ({method})')
        plt.tight_layout()
        plt.show()
        
        return feature_scores
        
    def dimensionality_reduction(self, methods=['pca', 'tsne', 'umap'], save_plots=True):
        """
        Perform dimensionality reduction for visualization and analysis
        
        Parameters:
        -----------
        methods : list
            List of methods to apply ('pca', 'tsne', 'umap')
        save_plots : bool
            Whether to save the plots
        """
        if self.features is None:
            print("No features available for dimensionality reduction!")
            return
            
        # Standardize features
        if self.scaler is None:
            self.scaler = StandardScaler()
            scaled_features = self.scaler.fit_transform(self.features)
        else:
            scaled_features = self.scaler.transform(self.features)
            
        fig, axes = plt.subplots(1, len(methods), figsize=(6*len(methods), 5))
        if len(methods) == 1:
            axes = [axes]
            
        for i, method in enumerate(methods):
            print(f"\nApplying {method.upper()}...")
            
            if method == 'pca':
                reducer = PCA(n_components=2, random_state=42)
                embedding = reducer.fit_transform(scaled_features)
                explained_var = reducer.explained_variance_ratio_
                title = f'PCA (Explained Variance: {explained_var.sum():.3f})'
                
            elif method == 'tsne':
                reducer = TSNE(n_components=2, random_state=42, perplexity=30)
                embedding = reducer.fit_transform(scaled_features)
                title = 't-SNE'
                
            elif method == 'umap':
                try:
                    reducer = UMAP(n_components=2, random_state=42)
                    embedding = reducer.fit_transform(scaled_features)
                    title = 'UMAP'
                except ImportError:
                    print("UMAP not available, skipping...")
                    continue
                    
            # Plot
            scatter = axes[i].scatter(embedding[:, 0], embedding[:, 1], 
                                    c=self.labels.astype('category').cat.codes if self.labels is not None else 'blue', 
                                    cmap='tab10', alpha=0.6, s=50)
            axes[i].set_title(title)
            axes[i].set_xlabel('Component 1')
            axes[i].set_ylabel('Component 2')
            
            if self.labels is not None:
                plt.colorbar(scatter, ax=axes[i])
                
        plt.tight_layout()
        if save_plots:
            plt.savefig('neurodegeneration_dimensionality_reduction.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def train_models(self, test_size=0.2, random_state=42):
        """
        Train multiple machine learning models for classification
        
        Parameters:
        -----------
        test_size : float
            Proportion of data to use for testing
        random_state : int
            Random state for reproducibility
        """
        if self.features is None or self.labels is None:
            print("Features and labels must be available for model training!")
            return
            
        print("\n" + "="*50)
        print("MODEL TRAINING")
        print("="*50)
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            self.features, self.labels, test_size=test_size, 
            random_state=random_state, stratify=self.labels
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Define models
        models = {
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=random_state),
            'Gradient Boosting': GradientBoostingClassifier(random_state=random_state),
            'Logistic Regression': LogisticRegression(random_state=random_state, max_iter=1000),
            'SVM': SVC(random_state=random_state, probability=True)
        }
        
        # Train and evaluate models
        results = {}
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            
            # Train model
            if 'SVM' in name or 'Logistic' in name:
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                y_prob = model.predict_proba(X_test_scaled)[:, 1] if len(np.unique(self.labels)) == 2 else None
            else:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                y_prob = model.predict_proba(X_test)[:, 1] if len(np.unique(self.labels)) == 2 else None
                
            # Cross-validation
            cv_scores = cross_val_score(model, X_train_scaled if 'SVM' in name or 'Logistic' in name else X_train, 
                                      y_train, cv=5, scoring='accuracy')
            
            # Store results
            results[name] = {
                'model': model,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'predictions': y_pred,
                'probabilities': y_prob,
                'test_accuracy': (y_pred == y_test).mean()
            }
            
            print(f"CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
            print(f"Test Accuracy: {results[name]['test_accuracy']:.4f}")
            
        self.models = results
        self.test_data = (X_test, y_test)
        
        # Model comparison
        comparison_df = pd.DataFrame({
            'Model': list(results.keys()),
            'CV_Mean': [results[m]['cv_mean'] for m in results.keys()],
            'CV_Std': [results[m]['cv_std'] for m in results.keys()],
            'Test_Accuracy': [results[m]['test_accuracy'] for m in results.keys()]
        }).sort_values('Test_Accuracy', ascending=False)
        
        print("\n" + "="*50)
        print("MODEL COMPARISON")
        print("="*50)
        print(comparison_df.to_string(index=False))
        
        return comparison_df
        
    def evaluate_models(self, save_plots=True):
        """
        Comprehensive model evaluation with plots and metrics
        """
        if not self.models:
            print("No trained models available!")
            return
            
        X_test, y_test = self.test_data
        
        # Classification reports
        for name, result in self.models.items():
            print(f"\n{name} Classification Report:")
            print("-" * 40)
            print(classification_report(y_test, result['predictions']))
            
        # Confusion matrices
        n_models = len(self.models)
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.ravel()
        
        for i, (name, result) in enumerate(self.models.items()):
            if i < 4:
                cm = confusion_matrix(y_test, result['predictions'])
                sns.heatmap(cm, annot=True, fmt='d', ax=axes[i], cmap='Blues')
                axes[i].set_title(f'{name} - Confusion Matrix')
                axes[i].set_xlabel('Predicted')
                axes[i].set_ylabel('Actual')
                
        plt.tight_layout()
        if save_plots:
            plt.savefig('neurodegeneration_confusion_matrices.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # ROC curves (for binary classification)
        if len(np.unique(y_test)) == 2:
            plt.figure(figsize=(10, 8))
            
            for name, result in self.models.items():
                if result['probabilities'] is not None:
                    fpr, tpr, _ = roc_curve(y_test, result['probabilities'])
                    auc_score = roc_auc_score(y_test, result['probabilities'])
                    plt.plot(fpr, tpr, label=f'{name} (AUC = {auc_score:.3f})')
                    
            plt.plot([0, 1], [0, 1], 'k--', label='Random')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('ROC Curves')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            if save_plots:
                plt.savefig('neurodegeneration_roc_curves.png', dpi=300, bbox_inches='tight')
            plt.show()
            
    def generate_report(self, output_file='neurodegeneration_analysis_report.txt'):
        """
        Generate a comprehensive analysis report
        """
        report = []
        report.append("NEURODEGENERATION ANALYSIS REPORT")
        report.append("=" * 50)
        report.append(f"Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Dataset information
        report.append("DATASET INFORMATION")
        report.append("-" * 30)
        for name, data in self.datasets.items():
            report.append(f"{name}: {data.shape[0]} samples, {data.shape[1]} features")
        
        if self.integrated_data is not None:
            report.append(f"\nIntegrated Dataset: {self.integrated_data.shape[0]} samples, {self.integrated_data.shape[1]} features")
        
        # Model performance
        if self.models:
            report.append("\nMODEL PERFORMANCE")
            report.append("-" * 30)
            for name, result in self.models.items():
                report.append(f"{name}:")
                report.append(f"  Cross-validation: {result['cv_mean']:.4f} (+/- {result['cv_std'] * 2:.4f})")
                report.append(f"  Test accuracy: {result['test_accuracy']:.4f}")
                report.append("")
        
        # Save report
        with open(output_file, 'w') as f:
            f.write('\n'.join(report))
        
        print(f"Report saved to: {output_file}")
        
        return '\n'.join(report)


def main_workflow():
    """
    Main workflow function demonstrating the complete analysis pipeline
    """
    print("🧠 NEURODEGENERATION LEARNING ANALYSIS WORKFLOW")
    print("=" * 60)
    
    # Initialize the integrator
    integrator = NeuroDatasetIntegrator()
    
    # Example workflow - replace with your actual dataset paths
    print("\n📁 STEP 1: Loading Datasets")
    print("-" * 30)
    
    # Load your datasets here - replace with actual file paths
    # integrator.load_dataset('dataset1', 'path/to/dataset1.csv')
    # integrator.load_dataset('dataset2', 'path/to/dataset2.csv')
    # integrator.load_dataset('latest_dataset1', 'path/to/latest_dataset1.csv')
    # integrator.load_dataset('latest_dataset2', 'path/to/latest_dataset2.csv')
    
    print("⚠️  Please update the file paths above with your actual dataset locations")
    
    # Example of how to use the workflow with placeholder data
    # Uncomment and modify the following sections based on your actual data
    
    """
    # STEP 2: Preprocess individual datasets
    print("\n🔄 STEP 2: Preprocessing Datasets")
    print("-" * 30)
    
    for dataset_name in integrator.datasets.keys():
        integrator.preprocess_dataset(
            dataset_name=dataset_name,
            target_column='diagnosis',  # Adjust based on your target column
            drop_columns=['patient_id', 'sample_id'],  # Adjust based on your data
            handle_missing='fill_median'
        )
    
    # STEP 3: Integrate datasets
    print("\n🔗 STEP 3: Integrating Datasets")
    print("-" * 30)
    
    integrator.integrate_datasets(
        integration_method='concatenate',  # or 'merge', 'feature_union'
        target_column='diagnosis'
    )
    
    # STEP 4: Exploratory Data Analysis
    print("\n📊 STEP 4: Exploratory Data Analysis")
    print("-" * 30)
    
    integrator.perform_eda(save_plots=True)
    
    # STEP 5: Feature Selection
    print("\n🎯 STEP 5: Feature Selection")
    print("-" * 30)
    
    feature_scores = integrator.feature_selection(
        method='mutual_info',
        k_features=100
    )
    
    # STEP 6: Dimensionality Reduction
    print("\n📉 STEP 6: Dimensionality Reduction")
    print("-" * 30)
    
    integrator.dimensionality_reduction(
        methods=['pca', 'tsne'],
        save_plots=True
    )
    
    # STEP 7: Model Training
    print("\n🤖 STEP 7: Model Training")
    print("-" * 30)
    
    comparison_df = integrator.train_models(test_size=0.2)
    
    # STEP 8: Model Evaluation
    print("\n📈 STEP 8: Model Evaluation")
    print("-" * 30)
    
    integrator.evaluate_models(save_plots=True)
    
    # STEP 9: Generate Report
    print("\n📄 STEP 9: Generating Report")
    print("-" * 30)
    
    report = integrator.generate_report()
    print("Analysis complete! Check the generated files and report.")
    """
    
    return integrator


if __name__ == "__main__":
    # Run the main workflow
    integrator = main_workflow()
    
    print("\n🎉 Workflow template ready!")
    print("\nTo use this workflow:")
    print("1. Update the dataset file paths in the main_workflow() function")
    print("2. Adjust preprocessing parameters based on your data structure")
    print("3. Modify target_column and feature names as needed")
    print("4. Uncomment the workflow steps and run the analysis")
    print("\nFor questions about specific modifications, please provide:")
    print("- Your dataset file paths and formats")
    print("- Column names and data structure")
    print("- Specific analysis requirements")