#!/usr/bin/env python3
"""
Immediate Implementation Starter Script
Neurodegeneration Analysis Study - Day 1 Setup

This script gets you started immediately with your study implementation.
Run this first to set up your environment and begin data acquisition.
"""

import os
import sys
import subprocess
import urllib.request
from pathlib import Path
from datetime import datetime

def print_header(text):
    """Print formatted header"""
    print("\n" + "="*60)
    print(f"🧠 {text}")
    print("="*60)

def print_step(step_num, description):
    """Print formatted step"""
    print(f"\n📋 STEP {step_num}: {description}")
    print("-" * 50)

def setup_project_structure():
    """Create the complete project directory structure"""
    print_step(1, "Creating Project Directory Structure")
    
    directories = [
        'neurodegeneration_study',
        'neurodegeneration_study/data/raw',
        'neurodegeneration_study/data/processed', 
        'neurodegeneration_study/data/integrated',
        'neurodegeneration_study/notebooks',
        'neurodegeneration_study/src',
        'neurodegeneration_study/results/figures',
        'neurodegeneration_study/results/models',
        'neurodegeneration_study/results/reports',
        'neurodegeneration_study/results/tables',
        'neurodegeneration_study/tests',
        'neurodegeneration_study/config',
        'neurodegeneration_study/docs'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created: {directory}")
    
    return Path('neurodegeneration_study')

def create_environment_files(project_root):
    """Create conda environment and requirements files"""
    print_step(2, "Creating Environment Configuration Files")
    
    # Create requirements.txt
    requirements = """
# Core Data Science Libraries
pandas>=1.5.0
numpy>=1.21.0
scipy>=1.9.0
scikit-learn>=1.1.0
matplotlib>=3.5.0
seaborn>=0.11.0
plotly>=5.10.0

# Bioinformatics Libraries
GEOparse>=2.0.3
biopython>=1.79
pybiomart>=0.2.0

# Machine Learning Enhancement
xgboost>=1.6.0
lightgbm>=3.3.0
optuna>=3.0.0
hyperopt>=0.2.7
shap>=0.41.0

# Dimensionality Reduction
umap-learn>=0.5.3
scikit-learn>=1.1.0

# Statistical Analysis
statsmodels>=0.13.0
pingouin>=0.5.0

# Jupyter and Development
jupyter>=1.0.0
jupyterlab>=3.4.0
ipywidgets>=7.7.0

# Utilities
tqdm>=4.64.0
joblib>=1.1.0
dill>=0.3.5
"""
    
    with open(project_root / 'requirements.txt', 'w') as f:
        f.write(requirements.strip())
    print("✓ Created requirements.txt")
    
    # Create environment.yml for conda
    env_yml = f"""
name: neurodegeneration
channels:
  - conda-forge
  - bioconda
  - defaults
dependencies:
  - python=3.9
  - pip
  - pip:
    - -r file:requirements.txt
"""
    
    with open(project_root / 'environment.yml', 'w') as f:
        f.write(env_yml.strip())
    print("✓ Created environment.yml")

def create_initial_config(project_root):
    """Create initial configuration file"""
    print_step(3, "Creating Initial Configuration")
    
    config_content = '''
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
'''
    
    config_dir = project_root / 'config'
    with open(config_dir / 'config.py', 'w') as f:
        f.write(config_content)
    print("✓ Created config/config.py")

def create_data_acquisition_script(project_root):
    """Create GEO data acquisition script"""
    print_step(4, "Creating Data Acquisition Script")
    
    acquisition_script = '''
"""
GEO Dataset Acquisition Script
Downloads and processes GEO datasets for neurodegeneration analysis
"""

import GEOparse
import pandas as pd
import numpy as np
import os
from pathlib import Path
import pickle
from tqdm import tqdm

class GEODataAcquisition:
    def __init__(self, output_dir='data/raw'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def download_geo_series(self, geo_id, force_download=False):
        """Download GEO series data"""
        print(f"📥 Downloading {geo_id}...")
        
        # Check if already downloaded
        pkl_file = self.output_dir / f"{geo_id}.pkl"
        if pkl_file.exists() and not force_download:
            print(f"   {geo_id} already exists, loading from cache...")
            with open(pkl_file, 'rb') as f:
                gse = pickle.load(f)
        else:
            try:
                gse = GEOparse.get_GEO(geo=geo_id, destdir=str(self.output_dir))
                # Cache the downloaded data
                with open(pkl_file, 'wb') as f:
                    pickle.dump(gse, f)
                print(f"   ✓ Downloaded and cached {geo_id}")
            except Exception as e:
                print(f"   ❌ Error downloading {geo_id}: {str(e)}")
                return None, None
        
        # Extract expression data and metadata
        expression_data = self.extract_expression_matrix(gse)
        sample_metadata = self.extract_sample_metadata(gse)
        
        return expression_data, sample_metadata
    
    def extract_expression_matrix(self, gse):
        """Extract expression matrix from GEO series"""
        try:
            # Get the first platform data (adjust if multiple platforms)
            gpl_name = list(gse.gpls.keys())[0]
            gsm_names = list(gse.gsms.keys())
            
            # Create expression matrix
            expression_data = []
            for gsm_name in gsm_names:
                gsm = gse.gsms[gsm_name]
                if hasattr(gsm, 'table'):
                    expression_data.append(gsm.table['VALUE'].values)
                else:
                    print(f"Warning: No expression data found for {gsm_name}")
            
            if expression_data:
                expression_matrix = pd.DataFrame(
                    np.array(expression_data).T,
                    columns=gsm_names,
                    index=gse.gsms[gsm_names[0]].table['ID_REF'].values
                )
                return expression_matrix
            else:
                print("No expression data could be extracted")
                return None
                
        except Exception as e:
            print(f"Error extracting expression matrix: {str(e)}")
            return None
    
    def extract_sample_metadata(self, gse):
        """Extract sample metadata from GEO series"""
        try:
            metadata_list = []
            
            for gsm_name, gsm in gse.gsms.items():
                metadata = {
                    'sample_id': gsm_name,
                    'title': gsm.metadata.get('title', [''])[0],
                    'source_name': gsm.metadata.get('source_name_ch1', [''])[0],
                    'organism': gsm.metadata.get('organism_ch1', [''])[0],
                    'characteristics': gsm.metadata.get('characteristics_ch1', [])
                }
                
                # Parse characteristics for phenotype information
                for char in metadata['characteristics']:
                    if ':' in char:
                        key, value = char.split(':', 1)
                        metadata[key.strip().lower().replace(' ', '_')] = value.strip()
                
                metadata_list.append(metadata)
            
            return pd.DataFrame(metadata_list)
            
        except Exception as e:
            print(f"Error extracting metadata: {str(e)}")
            return None
    
    def save_processed_data(self, geo_id, expression_data, metadata):
        """Save processed data to files"""
        output_dir = self.output_dir.parent / 'processed'
        output_dir.mkdir(exist_ok=True)
        
        if expression_data is not None:
            expression_file = output_dir / f"{geo_id}_expression.csv"
            expression_data.to_csv(expression_file)
            print(f"   ✓ Saved expression data: {expression_file}")
        
        if metadata is not None:
            metadata_file = output_dir / f"{geo_id}_metadata.csv"
            metadata.to_csv(metadata_file, index=False)
            print(f"   ✓ Saved metadata: {metadata_file}")

def main():
    """Main acquisition workflow"""
    print("🧬 GEO DATA ACQUISITION PIPELINE")
    print("=" * 50)
    
    # Initialize acquisition class
    acquisitor = GEODataAcquisition()
    
    # Define datasets to download
    datasets = ['GSE63412', 'GSE110298', 'GSE205907']
    
    # Download each dataset
    for geo_id in datasets:
        print(f"\\n📊 Processing {geo_id}")
        print("-" * 30)
        
        # Download and extract data
        expression_data, metadata = acquisitor.download_geo_series(geo_id)
        
        if expression_data is not None and metadata is not None:
            # Save processed data
            acquisitor.save_processed_data(geo_id, expression_data, metadata)
            
            # Print summary
            print(f"   📈 Expression matrix: {expression_data.shape}")
            print(f"   📋 Metadata: {metadata.shape}")
        else:
            print(f"   ❌ Failed to process {geo_id}")
    
    print("\\n🎉 Data acquisition complete!")
    print("Next steps:")
    print("1. Review downloaded data in data/processed/")
    print("2. Run quality control analysis")
    print("3. Begin data integration")

if __name__ == "__main__":
    main()
'''
    
    src_dir = project_root / 'src'
    with open(src_dir / 'data_acquisition.py', 'w') as f:
        f.write(acquisition_script)
    print("✓ Created src/data_acquisition.py")

def create_quick_start_notebook(project_root):
    """Create initial analysis notebook"""
    print_step(5, "Creating Quick Start Notebook")
    
    notebook_content = '''{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Neurodegeneration Analysis - Quick Start\\n",
    "\\n",
    "This notebook gets you started with the neurodegeneration analysis pipeline.\\n",
    "\\n",
    "## Setup and Data Loading"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Import required libraries\\n",
    "import pandas as pd\\n",
    "import numpy as np\\n",
    "import matplotlib.pyplot as plt\\n",
    "import seaborn as sns\\n",
    "import sys\\n",
    "from pathlib import Path\\n",
    "\\n",
    "# Add src directory to path\\n",
    "sys.path.append('../src')\\n",
    "\\n",
    "# Import custom modules\\n",
    "from data_acquisition import GEODataAcquisition\\n",
    "\\n",
    "print('📚 Libraries imported successfully!')"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Quick data acquisition test\\n",
    "acquisitor = GEODataAcquisition(output_dir='../data/raw')\\n",
    "\\n",
    "# Test with one dataset first\\n",
    "print('🧪 Testing data acquisition with GSE63412...')\\n",
    "expression_data, metadata = acquisitor.download_geo_series('GSE63412')\\n",
    "\\n",
    "if expression_data is not None:\\n",
    "    print(f'✅ Success! Expression data shape: {expression_data.shape}')\\n",
    "    print(f'✅ Metadata shape: {metadata.shape}')\\n",
    "else:\\n",
    "    print('❌ Data acquisition failed - check internet connection and GEO availability')"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Quick data exploration\\n",
    "if expression_data is not None:\\n",
    "    print('📊 QUICK DATA EXPLORATION')\\n",
    "    print('=' * 40)\\n",
    "    print(f'Expression data shape: {expression_data.shape}')\\n",
    "    print(f'Number of genes: {expression_data.shape[0]:,}')\\n",
    "    print(f'Number of samples: {expression_data.shape[1]:,}')\\n",
    "    \\n",
    "    # Basic statistics\\n",
    "    print('\\\\nExpression value statistics:')\\n",
    "    print(expression_data.stack().describe())\\n",
    "    \\n",
    "    # Plot distribution\\n",
    "    plt.figure(figsize=(12, 4))\\n",
    "    \\n",
    "    plt.subplot(1, 2, 1)\\n",
    "    plt.hist(expression_data.values.flatten(), bins=50, alpha=0.7)\\n",
    "    plt.title('Expression Value Distribution')\\n",
    "    plt.xlabel('Expression Value')\\n",
    "    plt.ylabel('Frequency')\\n",
    "    \\n",
    "    plt.subplot(1, 2, 2)\\n",
    "    sample_means = expression_data.mean(axis=0)\\n",
    "    plt.hist(sample_means, bins=20, alpha=0.7, color='orange')\\n",
    "    plt.title('Sample Mean Expression Distribution')\\n",
    "    plt.xlabel('Mean Expression per Sample')\\n",
    "    plt.ylabel('Frequency')\\n",
    "    \\n",
    "    plt.tight_layout()\\n",
    "    plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Next Steps\\n",
    "\\n",
    "1. **Complete Data Acquisition**: Run the full data acquisition script for all datasets\\n",
    "2. **Quality Control**: Implement data quality assessment\\n",
    "3. **Preprocessing**: Normalize and clean the data\\n",
    "4. **Integration**: Combine datasets for analysis\\n",
    "5. **Feature Selection**: Identify informative genes\\n",
    "6. **Model Training**: Train machine learning models\\n",
    "7. **Validation**: Cross-validate results\\n",
    "\\n",
    "### Immediate Action Items:\\n",
    "- [ ] Verify all datasets download successfully\\n",
    "- [ ] Review metadata for phenotype information\\n",
    "- [ ] Check for batch effects across datasets\\n",
    "- [ ] Plan integration strategy"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.9.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}'''
    
    notebooks_dir = project_root / 'notebooks'
    with open(notebooks_dir / '00_quick_start.ipynb', 'w') as f:
        f.write(notebook_content)
    print("✓ Created notebooks/00_quick_start.ipynb")

def create_readme(project_root):
    """Create comprehensive README"""
    print_step(6, "Creating Project README")
    
    readme_content = f'''# Neurodegeneration Learning Analysis Study

**Project Created**: {datetime.now().strftime("%Y-%m-%d")}

## 🎯 Project Overview

This project implements a comprehensive machine learning pipeline for analyzing neurodegeneration datasets from GEO (Gene Expression Omnibus). The study integrates multiple datasets to identify biomarkers and develop predictive models for neurodegenerative diseases.

### Primary Datasets
- **GSE63412**: Alzheimer disease brain tissue expression
- **GSE110298**: Parkinson disease brain expression analysis  
- **GSE205907**: Neurodegeneration multi-region analysis

## 🚀 Quick Start

### 1. Environment Setup
```bash
# Create conda environment
conda env create -f environment.yml
conda activate neurodegeneration

# Or use pip
pip install -r requirements.txt
```

### 2. Data Acquisition
```bash
# Download GEO datasets
cd src
python data_acquisition.py
```

### 3. Initial Analysis
```bash
# Launch Jupyter notebook
jupyter lab notebooks/00_quick_start.ipynb
```

## 📁 Project Structure

```
neurodegeneration_study/
├── data/
│   ├── raw/              # Original GEO datasets
│   ├── processed/        # Cleaned data
│   └── integrated/       # Merged datasets
├── notebooks/            # Analysis notebooks
├── src/                  # Source code
├── results/
│   ├── figures/          # Plots and visualizations
│   ├── models/           # Trained models
│   ├── reports/          # Analysis reports
│   └── tables/           # Results tables
├── tests/                # Unit tests
├── config/               # Configuration files
└── docs/                 # Documentation
```

## 🔬 Analysis Pipeline

1. **Data Acquisition** (`src/data_acquisition.py`)
   - Download GEO datasets
   - Extract expression matrices
   - Parse sample metadata

2. **Quality Control** 
   - Assess data quality
   - Identify outliers
   - Batch effect detection

3. **Preprocessing**
   - Normalization
   - Filtering low-expression genes
   - Missing value imputation

4. **Integration**
   - Harmonize gene annotations
   - Merge datasets
   - Validate integration quality

5. **Feature Selection**
   - Differential expression analysis
   - Statistical feature selection
   - Biological relevance filtering

6. **Model Development**
   - Multiple algorithm comparison
   - Hyperparameter optimization
   - Cross-validation

7. **Validation**
   - Cross-dataset validation
   - Bootstrap confidence intervals
   - Biomarker validation

## 📊 Expected Outputs

- **Expression matrices** for each dataset
- **Integrated dataset** combining all sources
- **Feature importance rankings**
- **Trained ML models** with performance metrics  
- **Biomarker candidates** with biological annotations
- **Comprehensive analysis report**

## 🛠️ Development Guidelines

### Code Standards
- Follow PEP 8 style guidelines
- Include docstrings for all functions
- Add type hints where applicable
- Write unit tests for core functions

### Version Control
- Use meaningful commit messages
- Create feature branches for major changes
- Tag releases with version numbers

### Documentation
- Update README for significant changes
- Document analysis decisions in notebooks
- Maintain changelog for major updates

## 📈 Success Metrics

- **Model Performance**: AUC > 0.80 across validation sets
- **Cross-Dataset Generalization**: <10% performance drop
- **Feature Stability**: >80% overlap in bootstrap validation
- **Reproducibility**: 100% reproducible results

## 🔧 Troubleshooting

### Common Issues

1. **GEO Download Failures**
   - Check internet connection
   - Verify dataset availability
   - Try alternative download methods

2. **Memory Issues**
   - Use data chunking for large datasets
   - Implement dimensionality reduction
   - Consider cloud computing resources

3. **Integration Problems**
   - Check gene ID consistency
   - Validate sample metadata
   - Use robust integration methods

### Getting Help
- Check documentation in `docs/`
- Review example notebooks
- Open GitHub issues for bugs
- Contact project maintainers

## 📚 References

- Gene Expression Omnibus (GEO): https://www.ncbi.nlm.nih.gov/geo/
- GEOparse documentation: https://geoparse.readthedocs.io/
- Scikit-learn user guide: https://scikit-learn.org/stable/user_guide.html

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📞 Contact

For questions about this project, please contact:
- Project Lead: [Your Name]
- Email: [Your Email]
- Institution: [Your Institution]

---

**Note**: This is a research project. Results should be validated before clinical application.
'''
    
    with open(project_root / 'README.md', 'w') as f:
        f.write(readme_content)
    print("✓ Created README.md")

def create_setup_script(project_root):
    """Create automated setup script"""
    print_step(7, "Creating Automated Setup Script")
    
    setup_script = '''#!/bin/bash

# Automated Setup Script for Neurodegeneration Analysis
echo "🧠 Setting up Neurodegeneration Analysis Environment..."

# Check if conda is available
if command -v conda &> /dev/null; then
    echo "📦 Creating conda environment..."
    conda env create -f environment.yml
    echo "✅ Conda environment created! Activate with: conda activate neurodegeneration"
else
    echo "📦 Conda not found, using pip..."
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\\Scripts\\activate
    pip install -r requirements.txt
    echo "✅ Virtual environment created! Activate with: source venv/bin/activate"
fi

# Create initial directories if they don't exist
echo "📁 Ensuring all directories exist..."
mkdir -p data/raw data/processed data/integrated
mkdir -p results/figures results/models results/reports results/tables
mkdir -p tests docs

# Set up git repository
echo "🔧 Initializing git repository..."
git init
echo "data/raw/*.pkl" >> .gitignore
echo "data/processed/*.csv" >> .gitignore
echo "results/" >> .gitignore
echo "__pycache__/" >> .gitignore
echo "*.pyc" >> .gitignore
echo ".jupyter/" >> .gitignore
echo ".ipynb_checkpoints/" >> .gitignore

echo "🎉 Setup complete!"
echo ""
echo "Next steps:"
echo "1. Activate your environment (conda activate neurodegeneration)"
echo "2. Test data acquisition: cd src && python data_acquisition.py"
echo "3. Launch Jupyter: jupyter lab notebooks/00_quick_start.ipynb"
echo "4. Follow the implementation guide for detailed analysis steps"
'''
    
    with open(project_root / 'setup.sh', 'w') as f:
        f.write(setup_script)
    
    # Make script executable
    os.chmod(project_root / 'setup.sh', 0o755)
    print("✓ Created setup.sh (executable)")

def print_next_steps(project_root):
    """Print next steps for the user"""
    print_header("SETUP COMPLETE - NEXT STEPS")
    
    print(f"""
🎉 Your neurodegeneration analysis project is ready!

📁 Project location: {project_root.absolute()}

🚀 IMMEDIATE ACTIONS:

1. **Navigate to project directory:**
   cd {project_root}

2. **Set up environment:**
   bash setup.sh
   # OR manually:
   conda env create -f environment.yml
   conda activate neurodegeneration

3. **Test data acquisition:**
   cd src
   python data_acquisition.py

4. **Start analysis:**
   jupyter lab notebooks/00_quick_start.ipynb

📋 IMPLEMENTATION PHASES:

Week 1-2:  Study design and data acquisition
Week 3-4:  Data processing and integration  
Week 5-6:  Exploratory analysis and feature selection
Week 7-8:  Model development and training
Week 9-10: Validation and testing
Week 11:   Results analysis and reporting

📚 KEY FILES CREATED:
- requirements.txt & environment.yml (dependencies)
- config/config.py (analysis parameters)
- src/data_acquisition.py (GEO data download)
- notebooks/00_quick_start.ipynb (initial analysis)
- README.md (comprehensive documentation)

🔧 TROUBLESHOOTING:
- If GEO downloads fail: Check internet connection and dataset availability
- For memory issues: Consider using smaller datasets first or cloud computing
- For integration problems: Review gene ID consistency across datasets

📞 SUPPORT:
- Review the complete implementation guide (study_implementation_guide.md)
- Check notebooks for examples and documentation
- Follow the daily implementation checklist

Ready to revolutionize neurodegeneration research! 🧬✨
    """)

def main():
    """Main setup function"""
    print_header("NEURODEGENERATION STUDY IMPLEMENTATION SETUP")
    print("Starting automated project setup...")
    
    try:
        # Create project structure
        project_root = setup_project_structure()
        
        # Create configuration files
        create_environment_files(project_root)
        create_initial_config(project_root)
        
        # Create source code files
        create_data_acquisition_script(project_root)
        
        # Create documentation and notebooks
        create_quick_start_notebook(project_root)
        create_readme(project_root) 
        
        # Create setup automation
        create_setup_script(project_root)
        
        # Print next steps
        print_next_steps(project_root)
        
        return True
        
    except Exception as e:
        print(f"❌ Setup failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    if success:
        print("\\n✅ Setup completed successfully!")
    else:
        print("\\n❌ Setup failed. Please check the error messages above.")
    
    sys.exit(0 if success else 1)
'''

def main():
    """Main setup function"""
    print_header("NEURODEGENERATION STUDY IMPLEMENTATION SETUP")
    print("Starting automated project setup...")
    
    try:
        # Create project structure
        project_root = setup_project_structure()
        
        # Create configuration files
        create_environment_files(project_root)
        create_initial_config(project_root)
        
        # Create source code files
        create_data_acquisition_script(project_root)
        
        # Create documentation and notebooks
        create_quick_start_notebook(project_root)
        create_readme(project_root) 
        
        # Create setup automation
        create_setup_script(project_root)
        
        # Print next steps
        print_next_steps(project_root)
        
        return True
        
    except Exception as e:
        print(f"❌ Setup failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    if success:
        print("\n✅ Setup completed successfully!")
    else:
        print("\n❌ Setup failed. Please check the error messages above.")
    
    sys.exit(0 if success else 1)