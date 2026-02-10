# src/feature_selection.py - COMPLETE FIXED VERSION

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.feature_selection import SelectKBest, f_classif

class RNASeqFeatureSelector:
    """Feature selection for RNA-Seq - INDEX ALIGNMENT FIXED"""
    
    def __init__(self, X, y):
        self.X = X.reset_index(drop=True)  # FIX: Reset index here
        self.y = y.reset_index(drop=True)  # FIX: Reset index here
        self.selected_features = None
        
    def differential_expression_ttest(self, alpha=0.05):
        """T-test for differential expression - FIXED"""
        print(f"X shape: {self.X.shape}, y shape: {self.y.shape}")
        
        # Split by class
        class_0_mask = self.y == 0
        class_1_mask = self.y == 1
        
        class_0 = self.X[class_0_mask]
        class_1 = self.X[class_1_mask]
        
        print(f"Class 0 (Normal): {class_0.shape[0]} samples")
        print(f"Class 1 (COPD): {class_1.shape[0]} samples")
        
        # T-test per gene
        p_values, fold_changes = [], []
        for gene_idx in range(self.X.shape[1]):
            gene_0 = class_0.iloc[:, gene_idx]
            gene_1 = class_1.iloc[:, gene_idx]
            stat, p_val = stats.ttest_ind(gene_0, gene_1, nan_policy='omit')
            p_values.append(p_val)
            fc = gene_1.mean() - gene_0.mean()
            fold_changes.append(fc)
        
        de_results = pd.DataFrame({
            'gene': self.X.columns,
            'p_value': p_values,
            'log2_fold_change': fold_changes
        })
        de_results['p_adjusted'] = de_results['p_value'] * len(p_values)
        de_results['p_adjusted'] = de_results['p_adjusted'].clip(upper=1.0)
        
        significant = de_results[de_results['p_adjusted'] < alpha]
        self.selected_features = significant['gene'].tolist()
        print(f"DE genes (p < {alpha}): {len(self.selected_features)}")
        return de_results.sort_values('p_adjusted')
    
    def select_top_variance_genes(self, top_n=1000):
        """Select high variance genes"""
        variances = self.X.var(axis=0)
        top_genes = variances.nlargest(top_n).index.tolist()
        self.selected_features = top_genes
        print(f"Selected top {top_n} variable genes")
        return top_genes
    
    def univariate_feature_selection(self, k=500):
        """Univariate F-test selection"""
        selector = SelectKBest(score_func=f_classif, k=min(k, self.X.shape[1]))
        selector.fit(self.X, self.y)
        selected_mask = selector.get_support()
        self.selected_features = self.X.columns[selected_mask].tolist()
        
        scores = pd.DataFrame({
            'gene': self.X.columns,
            'f_score': selector.scores_,
            'p_value': selector.pvalues_
        }).sort_values('f_score', ascending=False)
        
        print(f"Selected {len(self.selected_features)} features using F-test")
        return scores
    
    def get_selected_data(self):
        """Return selected features"""
        if self.selected_features is None:
            # Default to top 1000 variable genes
            self.select_top_variance_genes(1000)
        return self.X[self.selected_features]
