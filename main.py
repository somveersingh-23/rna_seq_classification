# main.py - COMPLETE WORKING VERSION WITH MODEL SAVING

import os
import sys
import warnings
import pandas as pd
import numpy as np
from datetime import datetime


sys.path.append(os.path.dirname(__file__))
warnings.filterwarnings('ignore')


from src.data_loader import GEODataLoader
from src.preprocessing import RNASeqPreprocessor
from src.feature_selection import RNASeqFeatureSelector
from src.models import RNASeqClassifier
from src.visualization import RNASeqEDA


def print_header(text):
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70 + "\n")


def main():
    start_time = datetime.now()
    
    print("\n╔═══════════════════════════════════════════════════════════════╗")
    print("║       RNA-SEQ DISEASE CLASSIFICATION PROJECT                  ║")
    print("║       COPD vs Normal Lung Tissue Analysis (GSE57148)          ║")
    print("╚═══════════════════════════════════════════════════════════════╝\n")
    
    # STEP 1: DATA DOWNLOAD
    print_header("STEP 1: Downloading Dataset")
    
    if os.path.exists('./data/raw/expression_matrix.csv'):
        print("✓ Data exists. Loading...")
        expression_matrix = pd.read_csv('./data/raw/expression_matrix.csv', index_col=0)
        metadata = pd.read_csv('./data/raw/metadata.csv')
    else:
        loader = GEODataLoader('GSE57148')
        gse_data = loader.download_data()
        expression_matrix = loader.extract_expression_matrix()
        metadata = loader.extract_metadata()
        expression_matrix.to_csv('./data/raw/expression_matrix.csv')
        metadata.to_csv('./data/raw/metadata.csv', index=False)
    
    print(f"Expression matrix: {expression_matrix.shape}")
    print(f"Samples: {len(metadata)}")
    print(f"Disease distribution:\n{metadata['disease_status'].value_counts()}")
    
    # STEP 2: PREPROCESSING
    print_header("STEP 2: Preprocessing")
    
    preprocessor = RNASeqPreprocessor(expression_matrix, metadata)
    filtered_data = preprocessor.filter_low_expression_genes(min_counts=10, min_samples=20)
    normalized_data = preprocessor.tmm_normalization(log_transform=True)
    final_data, final_metadata = preprocessor.remove_outliers_iqr(multiplier=1.5)
    
    final_data.to_csv('./data/processed/normalized_expression.csv')
    final_metadata.to_csv('./data/processed/processed_metadata.csv', index=False)
    
    # STEP 3: EDA
    print_header("STEP 3: Exploratory Analysis")
    
    eda = RNASeqEDA(final_data, final_metadata)
    eda.plot_sample_distribution()
    pca_model, X_pca, pca_df = eda.perform_pca(n_components=2)
    eda.plot_variance_explained(n_components=20)
    eda.plot_top_variable_genes(top_n=50)
    
    # STEP 4: FEATURE SELECTION
    print_header("STEP 4: Feature Selection")
    
    X = final_data.T
    y = final_metadata['disease_status'].map({'Normal': 0, 'COPD': 1})
    X = X.loc[final_metadata['sample_id']]
    
    print(f"Initial features: {X.shape}")
    
    selector = RNASeqFeatureSelector(X, y)
    de_results = selector.differential_expression_ttest(alpha=0.01)
    de_results.to_csv('./results/differential_expression.csv', index=False)
    
    top_var_genes = selector.select_top_variance_genes(top_n=1000)
    univariate_scores = selector.univariate_feature_selection(k=500)
    univariate_scores.to_csv('./results/feature_scores.csv', index=False)
    
    X_selected = selector.get_selected_data()
    print(f"Final features: {X_selected.shape}")
    X_selected.to_csv('./data/processed/selected_features.csv')
    
    # STEP 5: MODELING
    print_header("STEP 5: Machine Learning")
    
    classifier = RNASeqClassifier(X_selected, y, test_size=0.2, random_state=42)
    
    classifier.train_logistic_regression()
    classifier.train_random_forest()
    classifier.train_xgboost()
    
    for model_name in ['Logistic Regression', 'Random Forest', 'XGBoost']:
        classifier.evaluate_model(model_name)
        classifier.plot_confusion_matrix(model_name)
    
    classifier.plot_roc_curve()
    feature_importance = classifier.get_feature_importance('Random Forest', top_n=20)
    feature_importance.to_csv('./results/feature_importance.csv', index=False)
    
    comparison = classifier.compare_models()
    comparison.to_csv('./results/model_comparison.csv')

    print("\n5.7 Saving trained models...")
    classifier.save_models()
    
    # STEP 6: INTERPRETATION
    print_header("STEP 6: Biological Interpretation")
    
    print("\nTop 20 Disease-Associated Genes:")
    print("-" * 70)
    for idx, row in feature_importance.head(20).iterrows():
        gene = row['gene']
        importance = row['importance']
        de_info = de_results[de_results['gene'] == gene]
        if len(de_info) > 0:
            fc = de_info['log2_fold_change'].values[0]
            p_val = de_info['p_adjusted'].values[0]
            reg = "UP" if fc > 0 else "DOWN"
            print(f"{idx+1:2d}. {gene:15s} | Imp: {importance:.4f} | FC: {fc:+.2f} | p: {p_val:.2e} | {reg}")
    
    # Save summary
    summary = f"""
RNA-SEQ DISEASE CLASSIFICATION - RESULTS SUMMARY
================================================
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}


DATASET
-------
Dataset: GSE57148 (COPD vs Normal)
Samples: {len(final_metadata)} ({(y==1).sum()} COPD, {(y==0).sum()} Normal)
Genes after filtering: {final_data.shape[0]}
Selected features: {X_selected.shape[1]}


BEST MODEL
----------
Model: {comparison['ROC AUC'].idxmax()}
ROC AUC: {comparison['ROC AUC'].max():.4f}
Accuracy: {comparison.loc[comparison['ROC AUC'].idxmax(), 'Accuracy']:.4f}
F1 Score: {comparison.loc[comparison['ROC AUC'].idxmax(), 'F1 Score']:.4f}


TOP 10 GENES
------------
{feature_importance.head(10)[['gene', 'importance']].to_string(index=False)}
"""
    
    with open('./results/project_summary.txt', 'w') as f:
        f.write(summary)
    
    # FINAL
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds() / 60
    
    print("\n╔═══════════════════════════════════════════════════════════════╗")
    print("║                    PIPELINE COMPLETED                          ║")
    print("╚═══════════════════════════════════════════════════════════════╝\n")
    
    print(f"Execution time: {duration:.2f} minutes")
    print("\nResults:")
    print("  📊 ./results/figures/ - All plots")
    print("  📄 ./results/project_summary.txt - Summary report")
    print("  📈 ./results/*.csv - Analysis results")
    print("  🧠 ./results/models/ - TRAINED MODELS SAVED")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
