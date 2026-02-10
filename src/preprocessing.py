# src/preprocessing.py

import numpy as np
import pandas as pd

class RNASeqPreprocessor:
    """RNA-Seq preprocessing pipeline"""
    
    def __init__(self, expression_df, metadata_df):
        self.expression_df = expression_df.copy()
        self.metadata_df = metadata_df.copy()
        self.filtered_df = None
        self.normalized_df = None
        
    def filter_low_expression_genes(self, min_counts=10, min_samples=20):
        """Remove low-expression genes"""
        print(f"Original genes: {self.expression_df.shape[0]}")
        expressed_samples = (self.expression_df > min_counts).sum(axis=1)
        keep_genes = expressed_samples >= min_samples
        self.filtered_df = self.expression_df[keep_genes]
        print(f"After filtering: {self.filtered_df.shape[0]} genes")
        return self.filtered_df
    
    def tmm_normalization(self, log_transform=True):
        """TMM normalization"""
        df = self.filtered_df.copy()
        print("Performing TMM normalization...")
        
        geometric_mean = np.exp(np.log(df + 1).mean(axis=1))
        scaling_factors = []
        
        for col in df.columns:
            ratios = (df[col] + 1) / (geometric_mean + 1)
            trimmed_mean = np.mean(np.log(ratios[ratios > 0]))
            scaling_factors.append(np.exp(trimmed_mean))
        
        normalized = df / np.array(scaling_factors)
        
        if log_transform:
            self.normalized_df = np.log2(normalized + 1)
        else:
            self.normalized_df = normalized
        
        print("✓ Normalization completed")
        return self.normalized_df
    
    def remove_outliers_iqr(self, multiplier=1.5):
        """Remove outlier samples"""
        total_expr = self.normalized_df.sum(axis=0)
        Q1, Q3 = total_expr.quantile(0.25), total_expr.quantile(0.75)
        IQR = Q3 - Q1
        outliers = (total_expr < Q1 - multiplier * IQR) | (total_expr > Q3 + multiplier * IQR)
        
        print(f"Outliers detected: {outliers.sum()}")
        self.normalized_df = self.normalized_df.loc[:, ~outliers]
        self.metadata_df = self.metadata_df[self.metadata_df['sample_id'].isin(self.normalized_df.columns)]
        print(f"Final samples: {self.normalized_df.shape[1]}")
        return self.normalized_df, self.metadata_df
