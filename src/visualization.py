# src/visualization.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

class RNASeqEDA:
    """EDA for RNA-Seq"""
    
    def __init__(self, expression_df, metadata_df):
        self.expression_df = expression_df
        self.metadata_df = metadata_df
        
    def plot_sample_distribution(self):
        """Plot sample distribution"""
        plt.figure(figsize=(8, 6))
        counts = self.metadata_df['disease_status'].value_counts()
        plt.bar(counts.index, counts.values, color=['#3498db', '#e74c3c'])
        plt.xlabel('Disease Status')
        plt.ylabel('Number of Samples')
        plt.title('Sample Distribution')
        plt.tight_layout()
        plt.savefig('./results/figures/sample_distribution.png', dpi=300)
        plt.close()
        
    def perform_pca(self, n_components=2):
        """Perform PCA"""
        X = self.expression_df.T
        pca = PCA(n_components=n_components)
        X_pca = pca.fit_transform(X)
        
        pca_df = pd.DataFrame(X_pca, columns=[f'PC{i+1}' for i in range(n_components)], index=X.index)
        pca_df = pca_df.merge(self.metadata_df[['sample_id', 'disease_status']], left_index=True, right_on='sample_id', how='left')
        
        plt.figure(figsize=(10, 8))
        colors = {'COPD': '#e74c3c', 'Normal': '#3498db'}
        for disease, group in pca_df.groupby('disease_status'):
            plt.scatter(group['PC1'], group['PC2'], label=disease, c=colors.get(disease, '#95a5a6'), s=100, alpha=0.7)
        
        plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        plt.title('PCA: COPD vs Normal')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig('./results/figures/pca_plot.png', dpi=300)
        plt.close()
        
        return pca, X_pca, pca_df
    
    def plot_variance_explained(self, n_components=20):
        """Plot variance explained"""
        X = self.expression_df.T
        pca = PCA(n_components=n_components)
        pca.fit(X)
        
        cumulative_var = np.cumsum(pca.explained_variance_ratio_)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        ax1.bar(range(1, n_components+1), pca.explained_variance_ratio_)
        ax1.set_xlabel('Principal Component')
        ax1.set_ylabel('Variance Explained')
        ax1.set_title('Variance per Component')
        
        ax2.plot(range(1, n_components+1), cumulative_var, marker='o')
        ax2.axhline(y=0.8, linestyle='--', color='gray')
        ax2.set_xlabel('Number of Components')
        ax2.set_ylabel('Cumulative Variance')
        ax2.set_title('Cumulative Variance')
        ax2.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('./results/figures/variance_explained.png', dpi=300)
        plt.close()
    
    def plot_top_variable_genes(self, top_n=50):
        """Plot heatmap of top variable genes"""
        gene_var = self.expression_df.var(axis=1)
        top_genes = gene_var.nlargest(top_n).index
        top_genes_df = self.expression_df.loc[top_genes]
        
        plt.figure(figsize=(14, 10))
        sns.clustermap(top_genes_df, cmap='RdBu_r', center=0, figsize=(14, 10), yticklabels=False)
        plt.suptitle(f'Top {top_n} Most Variable Genes', y=1.0)
        plt.savefig('./results/figures/top_variable_genes.png', dpi=300, bbox_inches='tight')
        plt.close()
