# src/models.py - COMPLETE WITH MODEL SAVING (PERFECT INDENTATION)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
from datetime import datetime
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score, confusion_matrix, roc_curve)

class RNASeqClassifier:
    """ML models for RNA-Seq classification WITH MODEL SAVING"""
    
    def __init__(self, X, y, test_size=0.2, random_state=42):
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        self.models = {}
        self.results = {}
        print(f"Train: {self.X_train.shape[0]}, Test: {self.X_test.shape[0]}, Features: {self.X_train.shape[1]}")
        
    def train_logistic_regression(self):
        print("\n--- Training Logistic Regression ---")
        param_grid = {'C': [0.001, 0.01, 0.1, 1, 10]}
        lr = LogisticRegression(random_state=42, max_iter=1000)
        grid = GridSearchCV(lr, param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
        grid.fit(self.X_train, self.y_train)
        self.models['Logistic Regression'] = grid.best_estimator_
        print(f"Best C: {grid.best_params_['C']}, CV AUC: {grid.best_score_:.4f}")
        return grid.best_estimator_
    
    def train_random_forest(self):
        print("\n--- Training Random Forest ---")
        param_grid = {'n_estimators': [100, 200], 'max_depth': [10, 20, None]}
        rf = RandomForestClassifier(random_state=42, n_jobs=-1)
        grid = GridSearchCV(rf, param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
        grid.fit(self.X_train, self.y_train)
        self.models['Random Forest'] = grid.best_estimator_
        print(f"Best params: {grid.best_params_}, CV AUC: {grid.best_score_:.4f}")
        return grid.best_estimator_
    
    def train_xgboost(self):
        print("\n--- Training XGBoost ---")
        param_grid = {'n_estimators': [100, 200], 'max_depth': [3, 5], 'learning_rate': [0.01, 0.1]}
        xgb = XGBClassifier(random_state=42, eval_metric='logloss')
        grid = GridSearchCV(xgb, param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
        grid.fit(self.X_train, self.y_train)
        self.models['XGBoost'] = grid.best_estimator_
        print(f"Best params: {grid.best_params_}, CV AUC: {grid.best_score_:.4f}")
        return grid.best_estimator_
    
    def evaluate_model(self, model_name):
        model = self.models[model_name]
        y_pred = model.predict(self.X_test)
        y_pred_proba = model.predict_proba(self.X_test)[:, 1]
        
        metrics = {
            'Accuracy': accuracy_score(self.y_test, y_pred),
            'Precision': precision_score(self.y_test, y_pred),
            'Recall': recall_score(self.y_test, y_pred),
            'F1 Score': f1_score(self.y_test, y_pred),
            'ROC AUC': roc_auc_score(self.y_test, y_pred_proba)
        }
        
        self.results[model_name] = {
            'metrics': metrics,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'confusion_matrix': confusion_matrix(self.y_test, y_pred)
        }
        
        print(f"\n=== {model_name} Results ===")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")
        return metrics
    
    def plot_confusion_matrix(self, model_name):
        cm = self.results[model_name]['confusion_matrix']
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Normal', 'COPD'], yticklabels=['Normal', 'COPD'])
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(f'./results/figures/cm_{model_name.replace(" ", "_")}.png', dpi=300)
        plt.close()
    
    def plot_roc_curve(self):
        plt.figure(figsize=(10, 8))
        for model_name in self.results.keys():
            y_pred_proba = self.results[model_name]['probabilities']
            fpr, tpr, _ = roc_curve(self.y_test, y_pred_proba)
            auc = self.results[model_name]['metrics']['ROC AUC']
            plt.plot(fpr, tpr, linewidth=2, label=f'{model_name} (AUC={auc:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig('./results/figures/roc_curves.png', dpi=300)
        plt.close()
    
    def get_feature_importance(self, model_name, top_n=20):
        model = self.models[model_name]
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_[0])
        else:
            return None
        
        feature_imp = pd.DataFrame({
            'gene': self.X_train.columns,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        plt.figure(figsize=(10, 8))
        top = feature_imp.head(top_n)
        plt.barh(range(top_n), top['importance'].values)
        plt.yticks(range(top_n), top['gene'].values)
        plt.xlabel('Importance')
        plt.title(f'Top {top_n} Genes - {model_name}')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(f'./results/figures/importance_{model_name.replace(" ", "_")}.png', dpi=300)
        plt.close()
        return feature_imp
    
    def compare_models(self):
        comparison = pd.DataFrame({name: result['metrics'] for name, result in self.results.items()}).T
        print("\n=== Model Comparison ===")
        print(comparison.round(4))
        return comparison
    
    def save_models(self):
        """Save all trained models to disk - PERFECTLY INDENTED"""
        os.makedirs('./results/models', exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        for model_name, model in self.models.items():
            filename = f"./results/models/{model_name.replace(' ', '_')}_{timestamp}.joblib"
            joblib.dump(model, filename)
            print(f"✓ Saved {model_name}: {filename}")
        
        perf_df = pd.DataFrame([
            {'model': name, **res['metrics']} 
            for name, res in self.results.items()
        ])
        perf_df.to_csv(f'./results/models/model_performance_{timestamp}.csv', index=False)
        print("✓ Model performance summary saved")
