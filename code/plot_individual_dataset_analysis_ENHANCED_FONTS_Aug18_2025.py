#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ENHANCED FONT VERSION - August 18, 2025
Individual Dataset Analysis for RNG Sequence Scaling Study

This script creates journal-quality visualizations with enhanced fonts for better readability
and accessibility, preserving individual dataset information while showing both aggregated 
trends and dataset-specific variations.

Key Features:
1. Individual dataset performance tracking
2. Statistical analysis of dataset variability
3. Model performance consistency across datasets
4. RNG type discrimination analysis
5. Publication-ready figures with enhanced fonts for accessibility

Original script preserved as: plot_individual_dataset_analysis.py

Usage:
    python plot_individual_dataset_analysis_ENHANCED_FONTS_Aug18_2025.py [--results-dir PATH] [--output-dir PATH]
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import argparse
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Enhanced font settings for MAXIMUM visibility - August 19, 2025
plt.rcParams.update({
    'font.size': 16,           # Base font size (increased from 11)
    'axes.titlesize': 22,      # Subplot titles (increased from 14)
    'axes.labelsize': 24,      # Axis labels (increased from 12)
    'xtick.labelsize': 20,     # X-axis tick labels (increased from 10)
    'ytick.labelsize': 20,     # Y-axis tick labels (increased from 10)
    'legend.fontsize': 18,     # Legend text (increased from 10)
    'figure.titlesize': 24,    # Main figure title (increased from 16)
    'figure.dpi': 300,         # High DPI for crisp text
    'savefig.dpi': 300,        # High DPI saving
    'savefig.bbox': 'tight',   # Tight bounding box
    'font.family': 'serif',    # Publication quality family
    'figure.figsize': (12, 9), # Larger figure size for enhanced readability
    'savefig.pad_inches': 0.1,
    'lines.linewidth': 2.0,    # Slightly thicker lines
    'lines.markersize': 6,     # Larger markers
})

# Publication-quality plot settings - COMMENTED OUT TO PRESERVE ENHANCED FONTS
# plt.rcParams.update({
#     'font.family': 'serif',
#     'font.size': 10,
#     'axes.labelsize': 11,
#     'axes.titlesize': 0,  # No titles for journal
#     'xtick.labelsize': 9,
#     'ytick.labelsize': 9,
#     'legend.fontsize': 9,
#     'figure.figsize': (8, 6),
#     'figure.dpi': 300,
#     'savefig.dpi': 300,
#     'savefig.bbox': 'tight',
#     'savefig.pad_inches': 0.1,
#     'lines.linewidth': 1.5,
#     'lines.markersize': 4,
# })

# Enhanced color schemes for better discrimination and accessibility
COLORS = {
    'QRNG': '#06D6A0',      # Bright Teal (more distinct)
    'PRNG': '#FF6B35',      # Bright Orange (high contrast)  
    'CS-PRNG': '#8338EC',   # Bright Purple (distinctive)
    'PP': '#118AB2',        # Ocean Blue (clear)
    'UP': '#073B4C',        # Dark Navy (high contrast)
}

# Enhanced marker sizes and styles
MARKERS = ['o', 's', '^', 'D', 'v', '>', '<', 'p', '*', 'h', 'H', '+', 'x']

# Distinctive color palette for multiple series
distinctive_colors = [
    '#FF6B35', '#F7931E', '#FFD23F', '#06D6A0', '#118AB2', 
    '#073B4C', '#A663CC', '#FF006E', '#8338EC', '#3A86FF',
    '#06FFA5', '#FFBE0B', '#FB8500', '#E85D04', '#DC2F02'
]

def load_data(results_dir):
    """Load and preprocess the results data with individual dataset tracking"""
    csv_path = os.path.join(results_dir, "sequence_scaling_results.csv")
    
    if not os.path.exists(csv_path):
        print(f"Error: Results file not found at {csv_path}")
        return None
    
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    if df.empty:
        print("Error: Empty results file")
        return None
    
    # Clean sequence size data
    if 'sequence_size' in df.columns:
        if df['sequence_size'].isna().any():
            if 'target_window_size' in df.columns:
                df.loc[df['sequence_size'].isna(), 'sequence_size'] = df.loc[df['sequence_size'].isna(), 'target_window_size']
        
        df['sequence_size'] = pd.to_numeric(df['sequence_size'], errors='coerce')
        mask = ~df['sequence_size'].isna()
        df.loc[mask, 'sequence_size'] = df.loc[mask, 'sequence_size'].astype(int)
    
    # Create composite identifiers
    df['data_type'] = df['rng_type'] + '_' + df['processed']
    df['dataset_id'] = df['dataset'].str.replace('.txt', '').str.replace('.dat', '')
    
    # Add efficiency metric
    if 'efficiency' not in df.columns:
        df['efficiency'] = df['improvement_factor'] / df['training_time']
    
    # Add log-transformed metrics for better visualization
    df['log_training_time'] = np.log10(df['training_time'] + 1e-6)
    df['log_sequence_size'] = np.log10(df['sequence_size'])
    
    print(f"Loaded {len(df)} rows from {df['dataset'].nunique()} unique datasets")
    print(f"RNG types: {sorted(df['rng_type'].unique())}")
    print(f"Models: {sorted(df['model_type'].unique())}")
    print(f"Sequence sizes: {sorted(df['sequence_size'].dropna().unique())}")
    
    return df

def create_dataset_variability_analysis(df, output_dir):
    """Analyze and plot variability across individual datasets with PP/UP distinction"""
    print("Creating dataset variability analysis...")
    
    # Create output directory
    var_dir = os.path.join(output_dir, "dataset_variability")
    os.makedirs(var_dir, exist_ok=True)
    
    # Get sequence sizes and models for statistics
    sequence_sizes = sorted(df['sequence_size'].dropna().unique())
    all_models = sorted(df['model_type'].unique())
    
    # Create separate plots for PP and UP data
    rng_types = sorted(df['rng_type'].unique())
    
    # Plot 1: PP data only
    fig1, ax1 = plt.subplots(figsize=(12, 8))
    pp_data = []
    pp_labels = []
    for rng_type in rng_types:
        rng_pp_data = df[(df['rng_type'] == rng_type) & (df['processed'] == 'PP')]['improvement_factor']
        if len(rng_pp_data) > 0:
            pp_data.append(rng_pp_data)
            pp_labels.append(rng_type)
    
    if pp_data:
        bp1 = ax1.boxplot(pp_data, patch_artist=True, labels=pp_labels)
        for patch in bp1['boxes']:
            patch.set_facecolor(COLORS['PP'])
            patch.set_alpha(0.7)
        ax1.set_ylabel('Improvement Factor')
        ax1.set_xlabel('RNG Type')
        ax1.grid(True, alpha=0.3)
        ax1.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig(os.path.join(var_dir, 'dataset_variability_boxplots_PP.pdf'))
    plt.savefig(os.path.join(var_dir, 'dataset_variability_boxplots_PP.png'))
    plt.close()
    
    # Plot 2: UP data only  
    fig2, ax2 = plt.subplots(figsize=(12, 8))
    up_data = []
    up_labels = []
    for rng_type in rng_types:
        rng_up_data = df[(df['rng_type'] == rng_type) & (df['processed'] == 'UP')]['improvement_factor']
        if len(rng_up_data) > 0:
            up_data.append(rng_up_data)
            up_labels.append(rng_type)
    
    if up_data:
        bp2 = ax2.boxplot(up_data, patch_artist=True, labels=up_labels)
        for patch in bp2['boxes']:
            patch.set_facecolor(COLORS['UP'])
            patch.set_alpha(0.7)
        ax2.set_ylabel('Improvement Factor')
        ax2.set_xlabel('RNG Type')
        ax2.grid(True, alpha=0.3)
        ax2.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig(os.path.join(var_dir, 'dataset_variability_boxplots_UP.pdf'))
    plt.savefig(os.path.join(var_dir, 'dataset_variability_boxplots_UP.png'))
    plt.close()

    # Create summary statistics file
    stats_file = os.path.join(var_dir, 'dataset_variability_statistics.txt')
    with open(stats_file, 'w') as f:
        f.write("Dataset Variability Analysis Statistics\n")
        f.write("=" * 50 + "\n\n")
        
        # Overall statistics by RNG type and processing state
        f.write("Overall Statistics by RNG Type and Processing State:\n")
        f.write("-" * 50 + "\n")
        
        for rng_type in sorted(df['rng_type'].unique()):
            f.write(f"\n{rng_type}:\n")
            rng_data = df[df['rng_type'] == rng_type]
            
            for proc_state in ['PP', 'UP']:
                proc_data = rng_data[rng_data['processed'] == proc_state]['improvement_factor']
                if len(proc_data) > 0:
                    f.write(f"  {proc_state}: median={proc_data.median():.2f}, "
                           f"mean={proc_data.mean():.2f}, std={proc_data.std():.2f}, "
                           f"CV={proc_data.std()/proc_data.mean():.3f}, "
                           f"min={proc_data.min():.2f}, max={proc_data.max():.2f}\n")
        
        # Statistics by sequence size
        f.write(f"\n\nStatistics by Sequence Size:\n")
        f.write("-" * 50 + "\n")
        
        for seq_size in sequence_sizes:
            seq_data = df[df['sequence_size'] == seq_size]
            f.write(f"\nSequence Size {int(seq_size/1000)}K:\n")
            
            for rng_type in sorted(seq_data['rng_type'].unique()):
                rng_seq_data = seq_data[seq_data['rng_type'] == rng_type]
                f.write(f"  {rng_type}:\n")
                
                for proc_state in ['PP', 'UP']:
                    proc_data = rng_seq_data[rng_seq_data['processed'] == proc_state]['improvement_factor']
                    if len(proc_data) > 0:
                        f.write(f"    {proc_state}: n={len(proc_data)}, "
                               f"median={proc_data.median():.2f}, "
                               f"mean={proc_data.mean():.2f}, "
                               f"std={proc_data.std():.2f}\n")
        
        # Model performance consistency
        f.write(f"\n\nModel Performance Consistency (CV across datasets):\n")
        f.write("-" * 50 + "\n")
        
        model_cv_data = []
        for model in all_models:
            model_data = df[df['model_type'] == model]
            for proc_state in ['PP', 'UP']:
                proc_data = model_data[model_data['processed'] == proc_state]
                if len(proc_data) > 0:
                    # Calculate CV across datasets for this model/processing state
                    dataset_means = proc_data.groupby('dataset_id')['improvement_factor'].mean()
                    if len(dataset_means) > 1:
                        cv = dataset_means.std() / dataset_means.mean()
                        model_cv_data.append({
                            'model': model,
                            'processing': proc_state,
                            'cv': cv,
                            'mean_improvement': dataset_means.mean(),
                            'n_datasets': len(dataset_means)
                        })
        
        for item in sorted(model_cv_data, key=lambda x: x['cv']):
            f.write(f"{item['model']} ({item['processing']}): CV={item['cv']:.3f}, "
                   f"mean={item['mean_improvement']:.2f}, n_datasets={item['n_datasets']}\n")
        
        # Outlier datasets
        f.write(f"\n\nOutlier Datasets (improvement factor > 100):\n")
        f.write("-" * 50 + "\n")
        
        outliers = df[df['improvement_factor'] > 100].sort_values('improvement_factor', ascending=False)
        for _, row in outliers.head(20).iterrows():
            f.write(f"{row['dataset_id']} ({row['rng_type']}, {row['processed']}): "
                   f"{row['improvement_factor']:.1f}x with {row['model_type']} "
                   f"({int(row['sequence_size']/1000)}K)\n")
    
    print(f"Dataset variability plots and statistics saved to {var_dir}")
    return stats_file

def create_model_consistency_analysis(df, output_dir):
    """Analyze model performance consistency across different datasets"""
    print("Creating model consistency analysis...")
    
    consist_dir = os.path.join(output_dir, "model_consistency")
    os.makedirs(consist_dir, exist_ok=True)
    
    # 1. Coefficient of variation for each model across datasets
    model_cv_data = []
    
    for model in df['model_type'].unique():
        model_data = df[df['model_type'] == model]
        
        for seq_size in sorted(model_data['sequence_size'].unique()):
            seq_data = model_data[model_data['sequence_size'] == seq_size]
            
            if len(seq_data) > 1:
                mean_perf = seq_data['improvement_factor'].mean()
                std_perf = seq_data['improvement_factor'].std()
                cv = std_perf / mean_perf if mean_perf > 0 else 0
                
                model_cv_data.append({
                    'model_type': model,
                    'sequence_size': seq_size,
                    'coefficient_of_variation': cv,
                    'mean_performance': mean_perf,
                    'std_performance': std_perf,
                    'n_datasets': len(seq_data)
                })
    
    cv_df = pd.DataFrame(model_cv_data)
    
    # Plot coefficient of variation
    fig, ax = plt.subplots(figsize=(16, 10))
    
    for seq_size in sorted(cv_df['sequence_size'].unique()):
        seq_cv = cv_df[cv_df['sequence_size'] == seq_size]
        ax.scatter(seq_cv['mean_performance'], seq_cv['coefficient_of_variation'], 
                  label=f'{int(seq_size/1000)}K sequences', alpha=0.7, s=80)
    
    ax.set_xlabel('Mean Improvement Factor', fontsize=26)
    ax.set_ylabel('Coefficient of Variation', fontsize=26)
    ax.tick_params(axis='both', which='major', labelsize=22)
    ax.legend(fontsize=20)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(consist_dir, 'model_consistency_scatter.pdf'))
    plt.savefig(os.path.join(consist_dir, 'model_consistency_scatter.png'))
    plt.close()
    
    # 2. Model ranking consistency across datasets
    fig, ax = plt.subplots(figsize=(14, 10))
    
    # Calculate model rankings for each dataset and sequence size combination
    rankings = []
    
    for dataset in df['dataset_id'].unique():
        for seq_size in sorted(df['sequence_size'].unique()):
            subset = df[(df['dataset_id'] == dataset) & (df['sequence_size'] == seq_size)]
            if len(subset) > 5:  # Only include if we have enough models
                subset_ranked = subset.sort_values('improvement_factor', ascending=False)
                for rank, (_, row) in enumerate(subset_ranked.iterrows(), 1):
                    rankings.append({
                        'dataset': dataset,
                        'sequence_size': seq_size,
                        'model_type': row['model_type'],
                        'rank': rank,
                        'rng_type': row['rng_type']
                    })
    
    rankings_df = pd.DataFrame(rankings)
    
    if not rankings_df.empty:
        # Create ranking consistency plot
        rank_consistency = rankings_df.groupby(['model_type', 'sequence_size'])['rank'].agg(['mean', 'std']).reset_index()
        
        for seq_size in sorted(rank_consistency['sequence_size'].unique()):
            seq_ranks = rank_consistency[rank_consistency['sequence_size'] == seq_size]
            ax.errorbar(seq_ranks['mean'], range(len(seq_ranks)), 
                       xerr=seq_ranks['std'], fmt='o', alpha=0.7, markersize=8,
                       label=f'{int(seq_size/1000)}K sequences')
        
        ax.set_xlabel('Average Rank (1=best)', fontsize=26)
        ax.set_ylabel('Model Index', fontsize=26)
        ax.set_yticks(range(len(seq_ranks)))
        ax.set_yticklabels(seq_ranks['model_type'], rotation=0, fontsize=18)
        ax.tick_params(axis='x', which='major', labelsize=22)
        ax.legend(fontsize=20)
        ax.grid(True, alpha=0.3)
        ax.invert_xaxis()  # Lower rank (better) on the right
    
    plt.tight_layout()
    plt.savefig(os.path.join(consist_dir, 'model_ranking_consistency.pdf'))
    plt.savefig(os.path.join(consist_dir, 'model_ranking_consistency.png'))
    plt.close()
    
    # Save CV data to CSV
    cv_df.to_csv(os.path.join(consist_dir, 'model_cv_analysis.csv'), index=False)
    
    # Save ranking data to CSV
    if not rankings_df.empty:
        rankings_df.to_csv(os.path.join(consist_dir, 'model_ranking_data.csv'), index=False)
        rank_consistency.to_csv(os.path.join(consist_dir, 'model_ranking_consistency.csv'), index=False)
    
    # Print CV summary for each model (aggregated across all sequence sizes)
    print("\nModel CV Analysis:")
    print("==================")
    cv_summary = cv_df.groupby('model_type').agg({
        'coefficient_of_variation': 'mean',
        'mean_performance': 'mean',
        'std_performance': 'mean'
    }).reset_index()
    cv_summary = cv_summary.sort_values('coefficient_of_variation')
    
    for _, row in cv_summary.iterrows():
        print(f"{row['model_type']}: CV = {row['coefficient_of_variation']:.3f}, "
              f"Mean = {row['mean_performance']:.2f}, Std = {row['std_performance']:.2f}")
    
    print(f"\nModel consistency plots and CSV files saved to {consist_dir}")

def create_rng_discrimination_analysis(df, output_dir):
    """Analyze how well models can discriminate between different RNG types
    
    Performs separate analysis for PP and UP data to avoid confounding effects.
    """
    print("Creating RNG discrimination analysis...")
    
    discrim_dir = os.path.join(output_dir, "rng_discrimination")
    os.makedirs(discrim_dir, exist_ok=True)
    
    # Separate analysis for PP and UP data
    for processed_state in ['PP', 'UP']:
        print(f"  Analyzing {processed_state} data...")
        df_subset = df[df['processed'] == processed_state]
        
        if len(df_subset) == 0:
            print(f"    No {processed_state} data found, skipping...")
            continue
        
        # 1. RNG type separation in performance space for this processing state
        fig, axes = plt.subplots(2, 2, figsize=(20, 14))
        seq_sizes = sorted(df_subset['sequence_size'].unique())
        
        for i, seq_size in enumerate(seq_sizes):
            row, col = i // 2, i % 2
            seq_data = df_subset[df_subset['sequence_size'] == seq_size]
            
            if len(seq_data) == 0:
                continue
                
            for rng_type in seq_data['rng_type'].unique():
                rng_subset = seq_data[seq_data['rng_type'] == rng_type]
                if len(rng_subset) > 0:
                    axes[row, col].scatter(rng_subset['training_time'], rng_subset['improvement_factor'],
                                         label=rng_type, alpha=0.6, color=COLORS[rng_type], s=80)
            
            axes[row, col].set_xlabel('Training Time (s)', fontsize=28)
            axes[row, col].set_ylabel('Improvement Factor', fontsize=28)
            axes[row, col].set_xscale('log')
            axes[row, col].legend(fontsize=22)
            axes[row, col].grid(True, alpha=0.3)
            axes[row, col].tick_params(axis='both', which='major', labelsize=24)
            axes[row, col].text(0.02, 0.98, f'{int(seq_size/1000)}K sequences', 
                               transform=axes[row, col].transAxes, fontsize=26, va='top', fontweight='bold')
        
        plt.suptitle(f'RNG Performance Separation - {processed_state} Data', fontsize=32, y=0.98, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(discrim_dir, f'rng_performance_separation_{processed_state}.pdf'))
        plt.savefig(os.path.join(discrim_dir, f'rng_performance_separation_{processed_state}.png'))
        plt.close()
        
        # 2. Principal Component Analysis for this processing state
        feature_data = []
        dataset_labels = []
        
        for dataset in df_subset['dataset_id'].unique():
            dataset_subset = df_subset[df_subset['dataset_id'] == dataset]
            rng_type = dataset_subset['rng_type'].iloc[0]
            
            # Create performance profile across models and sequence sizes
            profile = []
            for model in sorted(df['model_type'].unique()):
                for seq_size in sorted(df_subset['sequence_size'].unique()):
                    perf = dataset_subset[
                        (dataset_subset['model_type'] == model) & 
                        (dataset_subset['sequence_size'] == seq_size)
                    ]['improvement_factor']
                    
                    if len(perf) > 0:
                        profile.append(perf.iloc[0])
                    else:
                        profile.append(0)  # Missing data
            
            if len(profile) > 0 and any(p > 0 for p in profile):
                feature_data.append(profile)
                dataset_labels.append((dataset, rng_type))
        
        if len(feature_data) > 5:  # Need enough samples for PCA
            # Perform PCA
            scaler = StandardScaler()
            features_scaled = scaler.fit_transform(feature_data)
            
            pca = PCA(n_components=2)
            pca_result = pca.fit_transform(features_scaled)
            
            # Plot PCA results
            fig, ax = plt.subplots(figsize=(16, 12))
            
            rng_types_present = list(set([rt for _, rt in dataset_labels]))
            for rng_type in ['QRNG', 'PRNG', 'CS-PRNG']:
                if rng_type in rng_types_present:
                    indices = [i for i, (_, rt) in enumerate(dataset_labels) if rt == rng_type]
                    if indices:
                        ax.scatter(pca_result[indices, 0], pca_result[indices, 1], 
                                  label=f'{rng_type} ({len(indices)} datasets)', alpha=0.7, 
                                  color=COLORS[rng_type], s=150)  # Increased from 120 to 150
            
            ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=28)
            ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=28)
            ax.set_title(f'RNG Type Discrimination - {processed_state} Data', fontsize=32, fontweight='bold')
            ax.legend(fontsize=24)
            ax.grid(True, alpha=0.3)
            ax.tick_params(axis='both', which='major', labelsize=24)
            
            plt.tight_layout()
            plt.savefig(os.path.join(discrim_dir, f'rng_pca_discrimination_{processed_state}.pdf'))
            plt.savefig(os.path.join(discrim_dir, f'rng_pca_discrimination_{processed_state}.png'))
            plt.close()
            
            # Calculate silhouette scores for this processing state
            if len(rng_types_present) > 1:
                from sklearn.metrics import silhouette_score
                
                # Create labels for silhouette analysis
                silhouette_labels = [rt for _, rt in dataset_labels]
                
                # Calculate overall silhouette score
                try:
                    sil_score = silhouette_score(features_scaled, silhouette_labels)
                    print(f"    {processed_state} data silhouette score: {sil_score:.3f}")
                    
                    # Save detailed results
                    with open(os.path.join(discrim_dir, f'discrimination_results_{processed_state}.txt'), 'w') as f:
                        f.write(f"RNG Type Discrimination Analysis - {processed_state} Data\n")
                        f.write("=" * 50 + "\n\n")
                        f.write(f"Overall silhouette score: {sil_score:.3f}\n")
                        f.write(f"Explained variance (PC1, PC2): {pca.explained_variance_ratio_[0]:.1%}, {pca.explained_variance_ratio_[1]:.1%}\n")
                        f.write(f"Total explained variance: {pca.explained_variance_ratio_[:2].sum():.1%}\n\n")
                        
                        # Dataset counts by RNG type
                        f.write("Dataset counts by RNG type:\n")
                        for rng_type in rng_types_present:
                            count = len([rt for _, rt in dataset_labels if rt == rng_type])
                            f.write(f"  {rng_type}: {count} datasets\n")
                            
                except Exception as e:
                    print(f"    Could not calculate silhouette score for {processed_state}: {e}")
        else:
            print(f"    Insufficient data for PCA analysis in {processed_state} ({len(feature_data)} datasets)")
    
    # Create combined visualization showing the problem with mixing PP/UP
    print("  Creating combined PP/UP comparison...")
    fig, axes = plt.subplots(1, 3, figsize=(22, 8))
    
    # Combined analysis (original flawed approach)
    feature_data_combined = []
    dataset_labels_combined = []
    
    for dataset in df['dataset_id'].unique():
        dataset_subset = df[df['dataset_id'] == dataset]
        rng_type = dataset_subset['rng_type'].iloc[0]
        processed = dataset_subset['processed'].iloc[0]
        
        # Create performance profile across models and sequence sizes
        profile = []
        for model in sorted(df['model_type'].unique()):
            for seq_size in sorted(df['sequence_size'].unique()):
                perf = dataset_subset[
                    (dataset_subset['model_type'] == model) & 
                    (dataset_subset['sequence_size'] == seq_size)
                ]['improvement_factor']
                
                if len(perf) > 0:
                    profile.append(perf.iloc[0])
                else:
                    profile.append(0)  # Missing data
        
        if len(profile) > 0 and any(p > 0 for p in profile):
            feature_data_combined.append(profile)
            dataset_labels_combined.append((dataset, rng_type, processed))
    
    if len(feature_data_combined) > 10:
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(feature_data_combined)
        pca = PCA(n_components=2)
        pca_result = pca.fit_transform(features_scaled)
        
        # Plot 1: Combined (flawed) analysis
        for rng_type in ['QRNG', 'PRNG', 'CS-PRNG']:
            indices = [i for i, (_, rt, _) in enumerate(dataset_labels_combined) if rt == rng_type]
            if indices:
                axes[0].scatter(pca_result[indices, 0], pca_result[indices, 1], 
                              label=rng_type, alpha=0.8, color=COLORS[rng_type], s=120)  # Increased size and alpha
        axes[0].set_title('Combined PP+UP (Confounded)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Plot 2: By processing state
        for processed in ['PP', 'UP']:
            indices = [i for i, (_, _, p) in enumerate(dataset_labels_combined) if p == processed]
            if indices:
                # Enhanced colors for better discrimination
                color = '#118AB2' if processed == 'PP' else '#073B4C'  # Using enhanced colors
                axes[1].scatter(pca_result[indices, 0], pca_result[indices, 1], 
                              label=processed, alpha=0.8, color=color, s=120)  # Increased size and alpha
        axes[1].set_title('By Processing State')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # Plot 3: By RNG type AND processing state
        for rng_type in ['QRNG', 'PRNG', 'CS-PRNG']:
            for processed in ['PP', 'UP']:
                indices = [i for i, (_, rt, p) in enumerate(dataset_labels_combined) 
                          if rt == rng_type and p == processed]
                if indices:
                    marker = 'o' if processed == 'PP' else '^'
                    axes[2].scatter(pca_result[indices, 0], pca_result[indices, 1], 
                                  label=f'{rng_type}-{processed}', alpha=0.7, 
                                  color=COLORS[rng_type], marker=marker, s=120)  # Increased from 60 to 120
        axes[2].set_title('RNG Type + Processing State')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(discrim_dir, 'discrimination_comparison.pdf'))
        plt.savefig(os.path.join(discrim_dir, 'discrimination_comparison.png'))
        plt.close()
    
    print(f"RNG discrimination plots saved to {discrim_dir}")
    print("  Generated separate analyses for PP and UP data")
    print("  Created comparison showing confounding effects")

def create_scaling_efficiency_analysis(df, output_dir):
    """Analyze computational efficiency and scaling patterns"""
    print("Creating scaling efficiency analysis...")
    
    efficiency_dir = os.path.join(output_dir, "scaling_efficiency")
    os.makedirs(efficiency_dir, exist_ok=True)
    
    # 1. Training time scaling analysis
    fig, axes = plt.subplots(1, 3, figsize=(22, 8))
    
    # Plot for each RNG type
    for i, rng_type in enumerate(sorted(df['rng_type'].unique())):
        rng_data = df[df['rng_type'] == rng_type]
        
        # Get top 5 models by average performance
        top_models = rng_data.groupby('model_type')['improvement_factor'].mean().sort_values(ascending=False).head(5).index
        
        for j, model in enumerate(top_models):
            model_data = rng_data[rng_data['model_type'] == model]
            if len(model_data) > 0:
                # Group by sequence size and compute means
                scaling_data = model_data.groupby('sequence_size').agg({
                    'training_time': 'mean',
                    'improvement_factor': 'mean'
                }).reset_index()
                
                axes[i].loglog(scaling_data['sequence_size'], scaling_data['training_time'], 
                              marker=MARKERS[j % len(MARKERS)], label=model, alpha=0.8)
        
        axes[i].set_xlabel('Sequence Size')
        axes[i].set_ylabel('Training Time (s)')
        axes[i].legend(fontsize=18)
        axes[i].grid(True, alpha=0.3)
        axes[i].text(0.02, 0.98, rng_type, transform=axes[i].transAxes, 
                    fontsize=16, fontweight='bold', va='top')
    
    plt.tight_layout()
    plt.savefig(os.path.join(efficiency_dir, 'training_time_scaling.pdf'))
    plt.savefig(os.path.join(efficiency_dir, 'training_time_scaling.png'))
    plt.close()
    
    # 2. Efficiency frontier analysis
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # For each sequence size, plot efficiency frontier
    for seq_size in sorted(df['sequence_size'].unique()):
        seq_data = df[df['sequence_size'] == seq_size]
        
        # Create Pareto frontier based on improvement factor vs training time
        pareto_data = []
        
        for _, row in seq_data.iterrows():
            is_pareto = True
            for _, other_row in seq_data.iterrows():
                if (other_row['improvement_factor'] >= row['improvement_factor'] and 
                    other_row['training_time'] <= row['training_time'] and
                    (other_row['improvement_factor'] > row['improvement_factor'] or 
                     other_row['training_time'] < row['training_time'])):
                    is_pareto = False
                    break
            
            if is_pareto:
                pareto_data.append(row)
        
        if pareto_data:
            pareto_df = pd.DataFrame(pareto_data)
            pareto_df = pareto_df.sort_values('training_time')
            
            ax.plot(pareto_df['training_time'], pareto_df['improvement_factor'], 
                   marker='o', label=f'{int(seq_size/1000)}K sequences', alpha=0.7)
    
    ax.set_xlabel('Training Time (s)')
    ax.set_ylabel('Improvement Factor')
    ax.set_xscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(efficiency_dir, 'efficiency_frontier.pdf'))
    plt.savefig(os.path.join(efficiency_dir, 'efficiency_frontier.png'))
    plt.close()
    
    print(f"Scaling efficiency plots saved to {efficiency_dir}")

def create_statistical_summary_analysis(df, output_dir):
    """Create statistical summaries and correlation analysis"""
    print("Creating statistical summary analysis...")
    
    stats_dir = os.path.join(output_dir, "statistical_analysis")
    os.makedirs(stats_dir, exist_ok=True)
    
    # 1. Correlation matrix of key metrics
    metrics = ['improvement_factor', 'training_time', 'efficiency', 'test_accuracy', 
               'sequence_size', 'peak_memory_mb']
    
    correlation_data = df[metrics].corr()
    
    fig, ax = plt.subplots(figsize=(14, 10))
    mask = np.triu(np.ones_like(correlation_data, dtype=bool))
    sns.heatmap(correlation_data, mask=mask, annot=True, fmt='.2f', 
                cmap='RdBu_r', center=0, ax=ax, 
                cbar_kws={'label': 'Correlation Coefficient'})
    
    plt.tight_layout()
    plt.savefig(os.path.join(stats_dir, 'metrics_correlation_matrix.pdf'))
    plt.savefig(os.path.join(stats_dir, 'metrics_correlation_matrix.png'))
    plt.close()
    
    # 2. Statistical significance tests between RNG types
    significance_results = []
    
    for metric in ['improvement_factor', 'efficiency']:
        for seq_size in sorted(df['sequence_size'].unique()):
            seq_data = df[df['sequence_size'] == seq_size]
            
            rng_groups = []
            rng_names = []
            
            for rng_type in ['QRNG', 'PRNG', 'CS-PRNG']:
                rng_subset = seq_data[seq_data['rng_type'] == rng_type][metric]
                if len(rng_subset) > 0:
                    rng_groups.append(rng_subset)
                    rng_names.append(rng_type)
            
            if len(rng_groups) >= 2:
                # Perform ANOVA
                try:
                    f_stat, p_value = stats.f_oneway(*rng_groups)
                    significance_results.append({
                        'metric': metric,
                        'sequence_size': seq_size,
                        'f_statistic': f_stat,
                        'p_value': p_value,
                        'significant': p_value < 0.05
                    })
                except:
                    pass
    
    # Save significance results
    if significance_results:
        sig_df = pd.DataFrame(significance_results)
        sig_df.to_csv(os.path.join(stats_dir, 'statistical_significance_tests.csv'), index=False)
    
    # 3. Effect size analysis (Cohen's d between RNG types)
    effect_sizes = []
    
    for metric in ['improvement_factor', 'efficiency']:
        for seq_size in sorted(df['sequence_size'].unique()):
            seq_data = df[df['sequence_size'] == seq_size]
            
            rng_types = ['QRNG', 'PRNG', 'CS-PRNG']
            for i in range(len(rng_types)):
                for j in range(i+1, len(rng_types)):
                    group1 = seq_data[seq_data['rng_type'] == rng_types[i]][metric]
                    group2 = seq_data[seq_data['rng_type'] == rng_types[j]][metric]
                    
                    if len(group1) > 0 and len(group2) > 0:
                        # Calculate Cohen's d
                        pooled_std = np.sqrt(((len(group1)-1)*group1.var() + (len(group2)-1)*group2.var()) / 
                                           (len(group1) + len(group2) - 2))
                        cohens_d = (group1.mean() - group2.mean()) / pooled_std if pooled_std > 0 else 0
                        
                        effect_sizes.append({
                            'metric': metric,
                            'sequence_size': seq_size,
                            'comparison': f'{rng_types[i]} vs {rng_types[j]}',
                            'cohens_d': cohens_d,
                            'effect_size_category': 'small' if abs(cohens_d) < 0.5 else 
                                                  'medium' if abs(cohens_d) < 0.8 else 'large'
                        })
    
    if effect_sizes:
        effect_df = pd.DataFrame(effect_sizes)
        effect_df.to_csv(os.path.join(stats_dir, 'effect_size_analysis.csv'), index=False)
    
    # 4. PP/UP Separated Statistical Analysis
    print("Performing PP/UP separated statistical analysis...")
    
    # PP/UP separated ANOVA tests
    pp_up_significance = []
    
    for metric in ['improvement_factor', 'efficiency']:
        for seq_size in sorted(df['sequence_size'].unique()):
            seq_data = df[df['sequence_size'] == seq_size]
            
            # Separate analysis for PP and UP data
            for processing_state in ['PP', 'UP']:
                proc_data = seq_data[seq_data['processed'] == processing_state]
                
                rng_groups = []
                rng_names = []
                
                for rng_type in ['QRNG', 'PRNG', 'CS-PRNG']:
                    rng_subset = proc_data[proc_data['rng_type'] == rng_type][metric]
                    if len(rng_subset) > 0:
                        rng_groups.append(rng_subset)
                        rng_names.append(rng_type)
                
                if len(rng_groups) >= 2:
                    try:
                        f_stat, p_value = stats.f_oneway(*rng_groups)
                        pp_up_significance.append({
                            'metric': metric,
                            'sequence_size': seq_size,
                            'processing_state': processing_state,
                            'f_statistic': f_stat,
                            'p_value': p_value,
                            'significant': p_value < 0.05,
                            'rng_groups': '_vs_'.join(rng_names)
                        })
                    except:
                        pass
    
    # Save PP/UP separated significance results
    if pp_up_significance:
        pp_up_sig_df = pd.DataFrame(pp_up_significance)
        pp_up_sig_df.to_csv(os.path.join(stats_dir, 'pp_up_significance_tests.csv'), index=False)
    
    # 5. PP/UP Separated Effect Size Analysis
    pp_up_effect_sizes = []
    
    for metric in ['improvement_factor', 'efficiency']:
        for seq_size in sorted(df['sequence_size'].unique()):
            seq_data = df[df['sequence_size'] == seq_size]
            
            # Effect sizes within each processing state
            for processing_state in ['PP', 'UP']:
                proc_data = seq_data[seq_data['processed'] == processing_state]
                
                rng_types = ['QRNG', 'PRNG', 'CS-PRNG']
                for i in range(len(rng_types)):
                    for j in range(i+1, len(rng_types)):
                        group1 = proc_data[proc_data['rng_type'] == rng_types[i]][metric]
                        group2 = proc_data[proc_data['rng_type'] == rng_types[j]][metric]
                        
                        if len(group1) > 0 and len(group2) > 0:
                            pooled_std = np.sqrt(((len(group1)-1)*group1.var() + (len(group2)-1)*group2.var()) / 
                                               (len(group1) + len(group2) - 2))
                            cohens_d = (group1.mean() - group2.mean()) / pooled_std if pooled_std > 0 else 0
                            
                            pp_up_effect_sizes.append({
                                'metric': metric,
                                'sequence_size': seq_size,
                                'processing_state': processing_state,
                                'comparison': f'{rng_types[i]} vs {rng_types[j]}',
                                'cohens_d': cohens_d,
                                'effect_size_category': 'small' if abs(cohens_d) < 0.5 else 
                                                      'medium' if abs(cohens_d) < 0.8 else 'large'
                            })
            
            # Cross-processing state comparisons within RNG types
            for rng_type in ['QRNG', 'PRNG', 'CS-PRNG']:
                pp_group = seq_data[(seq_data['rng_type'] == rng_type) & (seq_data['processed'] == 'PP')][metric]
                up_group = seq_data[(seq_data['rng_type'] == rng_type) & (seq_data['processed'] == 'UP')][metric]
                
                if len(pp_group) > 0 and len(up_group) > 0:
                    pooled_std = np.sqrt(((len(pp_group)-1)*pp_group.var() + (len(up_group)-1)*up_group.var()) / 
                                       (len(pp_group) + len(up_group) - 2))
                    cohens_d = (pp_group.mean() - up_group.mean()) / pooled_std if pooled_std > 0 else 0
                    
                    pp_up_effect_sizes.append({
                        'metric': metric,
                        'sequence_size': seq_size,
                        'processing_state': 'PP_vs_UP',
                        'comparison': f'{rng_type}_PP vs {rng_type}_UP',
                        'cohens_d': cohens_d,
                        'effect_size_category': 'small' if abs(cohens_d) < 0.5 else 
                                              'medium' if abs(cohens_d) < 0.8 else 'large'
                    })
    
    if pp_up_effect_sizes:
        pp_up_effect_df = pd.DataFrame(pp_up_effect_sizes)
        pp_up_effect_df.to_csv(os.path.join(stats_dir, 'pp_up_effect_size_analysis.csv'), index=False)
    
    # 6. Processing State Impact Summary
    processing_impact = []
    
    for rng_type in ['QRNG', 'PRNG', 'CS-PRNG']:
        for metric in ['improvement_factor', 'efficiency']:
            pp_data = df[(df['rng_type'] == rng_type) & (df['processed'] == 'PP')][metric]
            up_data = df[(df['rng_type'] == rng_type) & (df['processed'] == 'UP')][metric]
            
            if len(pp_data) > 0 and len(up_data) > 0:
                processing_impact.append({
                    'rng_type': rng_type,
                    'metric': metric,
                    'pp_mean': pp_data.mean(),
                    'pp_std': pp_data.std(),
                    'pp_max': pp_data.max(),
                    'up_mean': up_data.mean(),
                    'up_std': up_data.std(),
                    'up_max': up_data.max(),
                    'improvement_ratio': up_data.mean() / pp_data.mean() if pp_data.mean() > 0 else np.nan,
                    'effect_size': abs(pp_data.mean() - up_data.mean()) / np.sqrt((pp_data.var() + up_data.var()) / 2)
                })
    
    if processing_impact:
        impact_df = pd.DataFrame(processing_impact)
        impact_df.to_csv(os.path.join(stats_dir, 'processing_state_impact_summary.csv'), index=False)
    
    print(f"PP/UP separated statistical analysis saved to {stats_dir}")
    
    print(f"Statistical analysis saved to {stats_dir}")

def create_dataset_summary_table(df, output_dir):
    """Create a comprehensive summary table of all datasets"""
    print("Creating dataset summary table...")
    
    # Create summary statistics for each dataset
    dataset_summary = df.groupby(['dataset_id', 'rng_type', 'processed']).agg({
        'improvement_factor': ['mean', 'std', 'max', 'min'],
        'training_time': ['mean', 'std'],
        'efficiency': ['mean', 'std'],
        'test_accuracy': ['mean', 'std'],
        'model_type': 'count'  # Number of models tested
    }).round(3)
    
    # Flatten column names
    dataset_summary.columns = ['_'.join(col).strip() for col in dataset_summary.columns.values]
    dataset_summary = dataset_summary.reset_index()
    
    # Save to CSV
    summary_path = os.path.join(output_dir, 'dataset_summary_statistics.csv')
    dataset_summary.to_csv(summary_path, index=False)
    
    # Create a more readable summary for the paper
    paper_summary = df.groupby(['rng_type', 'processed']).agg({
        'dataset_id': 'nunique',
        'improvement_factor': ['mean', 'std'],
        'efficiency': ['mean', 'std'],
        'training_time': ['mean', 'std']
    }).round(3)
    
    paper_summary.columns = ['_'.join(col).strip() for col in paper_summary.columns.values]
    paper_summary = paper_summary.reset_index()
    
    paper_path = os.path.join(output_dir, 'paper_summary_by_rng_type.csv')
    paper_summary.to_csv(paper_path, index=False)
    
    print(f"Summary tables saved to {output_dir}")
    
    return dataset_summary, paper_summary

def create_individual_dataset_heatmap(df, output_dir):
    """Create individual dataset heatmaps showing performance patterns for each specific generator"""
    print("Creating individual dataset heatmaps...")
    
    # Create output directory
    heatmap_dir = os.path.join(output_dir, "dataset_variability")
    os.makedirs(heatmap_dir, exist_ok=True)
    
    # Get sequence sizes and models
    sequence_sizes = sorted(df['sequence_size'].dropna().unique())
    all_models = sorted(df['model_type'].unique())
    
    # Create separate heatmap for each sequence size
    for seq_size in sequence_sizes:
        seq_data = df[df['sequence_size'] == seq_size]
        seq_label = f"{int(seq_size/1000)}K" if seq_size >= 1000 else f"{int(seq_size)}"
        
        if len(seq_data) == 0:
            continue
            
        # Create pivot table for heatmap - datasets vs models, averaged over PP/UP
        pivot_data = seq_data.groupby(['dataset_id', 'model_type'])['improvement_factor'].mean().unstack(fill_value=0)
        
        # Ensure all models are present in columns
        for model in all_models:
            if model not in pivot_data.columns:
                pivot_data[model] = 0
        
        # Reorder columns to match all_models order
        pivot_data = pivot_data[all_models]
        
        # Create the heatmap
        fig, ax = plt.subplots(figsize=(16, 12))
        
        # Use log scale for better visualization of improvement factors
        pivot_data_log = np.log10(pivot_data + 1)  # Add 1 to avoid log(0)
        
        sns.heatmap(
            pivot_data_log,
            ax=ax,
            cmap='viridis',
            annot=False,  # Don't annotate individual cells as there are too many
            fmt='.1f',
            cbar_kws={'label': 'log10(Improvement Factor + 1)', 'shrink': 0.8},
            xticklabels=True,
            yticklabels=True
        )
        
        ax.set_xlabel('Model Type', fontsize=18)
        ax.set_ylabel('Dataset ID', fontsize=18)
        ax.set_title(f'Individual Dataset Performance Heatmap - {seq_label} Sequences', fontsize=20, fontweight='bold', pad=20)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=18)
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=18)
        
        # Format colorbar
        cbar = ax.collections[0].colorbar
        cbar.ax.tick_params(labelsize=16)
        cbar.set_label('log10(Improvement Factor + 1)', fontsize=18)
        
        plt.tight_layout()
        plt.savefig(os.path.join(heatmap_dir, f'individual_dataset_heatmap_{seq_label}.pdf'))
        plt.savefig(os.path.join(heatmap_dir, f'individual_dataset_heatmap_{seq_label}.png'))
        plt.close()
    
    print(f"Individual dataset heatmaps saved to {heatmap_dir}")

def create_pp_up_cv_analysis(df, output_dir):
    """Analyze model performance consistency separated by processing state (PP/UP)"""
    print("Creating PP/UP separated CV analysis...")
    
    consist_dir = os.path.join(output_dir, "model_consistency")
    os.makedirs(consist_dir, exist_ok=True)
    
    # PP/UP separated CV analysis
    pp_up_cv_data = []
    
    for model in df['model_type'].unique():
        for proc_state in ['PP', 'UP']:
            model_proc_data = df[(df['model_type'] == model) & (df['processed'] == proc_state)]
            
            if len(model_proc_data) > 1:
                # Calculate overall CV across all sequences for this model+processing state
                mean_perf = model_proc_data['improvement_factor'].mean()
                std_perf = model_proc_data['improvement_factor'].std()
                cv = std_perf / mean_perf if mean_perf > 0 else 0
                
                pp_up_cv_data.append({
                    'model_type': model,
                    'processing_state': proc_state,
                    'coefficient_of_variation': cv,
                    'mean_performance': mean_perf,
                    'std_performance': std_perf,
                    'n_experiments': len(model_proc_data)
                })
    
    pp_up_cv_df = pd.DataFrame(pp_up_cv_data)
    pp_up_cv_df.to_csv(os.path.join(consist_dir, 'model_cv_analysis_pp_up_separated.csv'), index=False)
    
    # Create comparison table showing PP vs UP CV for each model
    cv_pivot = pp_up_cv_df.pivot(index='model_type', columns='processing_state', values='coefficient_of_variation')
    cv_pivot = cv_pivot.fillna(np.nan)
    
    # Sort by average CV across PP and UP
    cv_pivot['avg_cv'] = cv_pivot[['PP', 'UP']].mean(axis=1, skipna=True)
    cv_pivot = cv_pivot.sort_values('avg_cv')
    
    # Save the pivot table
    cv_pivot.to_csv(os.path.join(consist_dir, 'model_cv_comparison_pp_up.csv'))
    
    print("PP/UP separated CV analysis saved to model_consistency/")
    return pp_up_cv_df, cv_pivot

# ...existing code...

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Create individual dataset analysis plots for journal publication")
    parser.add_argument('--results-dir', type=str, 
                        default='/home/rithvik/Documents/ThesisWork/Work_QRNG_latest/sequence_scaling_results',
                        help='Directory containing sequence scaling results')
    parser.add_argument('--output-dir', type=str, 
                        default='/home/rithvik/Documents/ThesisWork/Work_QRNG_latest/plots/individual_dataset_analysis',
                        help='Directory to save the plots')
    
    args = parser.parse_args()
    
    print(f"Results directory: {args.results_dir}")
    print(f"Output directory: {args.output_dir}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load the data
    df = load_data(args.results_dir)
    
    if df is None:
        print("Failed to load data. Exiting.")
        return
    
    # Create all analysis plots
    create_dataset_variability_analysis(df, args.output_dir)
    create_individual_dataset_heatmap(df, args.output_dir)
    create_model_consistency_analysis(df, args.output_dir)
    create_pp_up_cv_analysis(df, args.output_dir)
    create_rng_discrimination_analysis(df, args.output_dir)
    create_scaling_efficiency_analysis(df, args.output_dir)
    create_statistical_summary_analysis(df, args.output_dir)
    
    # Create summary tables
    dataset_summary, paper_summary = create_dataset_summary_table(df, args.output_dir)
    
    print(f"\n{'='*60}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*60}")
    print(f"All individual dataset analysis plots saved to: {args.output_dir}")
    print(f"Dataset summary statistics: {len(dataset_summary)} datasets analyzed")
    print(f"Paper summary by RNG type: {len(paper_summary)} combinations analyzed")
    print("\nGenerated plot categories:")
    print("1. Dataset Variability Analysis - Shows distribution and variation across datasets")
    print("2. Model Consistency Analysis - Evaluates model performance stability")
    print("3. RNG Discrimination Analysis - Analyzes separation between RNG types")
    print("4. Scaling Efficiency Analysis - Computational efficiency and scaling patterns")
    print("5. Statistical Summary Analysis - Correlation and significance testing")
    print("\nAll plots are journal-ready (no titles) and saved in both PDF and PNG formats.")

if __name__ == "__main__":
    main()
