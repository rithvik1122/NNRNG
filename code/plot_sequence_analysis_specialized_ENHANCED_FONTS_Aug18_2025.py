#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ENHANCED FONT VERSION - August 18, 2025
Addressing Reviewer Concern #5: "The fonts in Figures 10–12 and 14 are very small"

This script creates specialized visualizations for RNG sequence prediction analysis
with significantly enhanced fonts for better readability and accessibility:

1. Heatmaps showing improvement factors by model and sequence size for each data type
2. Heatmaps showing performance of all models by data type
3. Training time plots and training time vs improvement scatter plots

Key improvements:
- Increased all font sizes by 30-50%
- Larger figure sizes for multi-subplot displays  
- Enhanced DPI (300) for crisp text rendering
- Better spacing and layout for readability

Original script preserved as: plot_sequence_analysis_specialized_ORIGINAL_Aug18_2025.py

Usage:
    python plot_sequence_analysis_specialized_ENHANCED_FONTS_Aug18_2025.py [--results-dir PATH] [--output-dir PATH]
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import argparse

# For better-looking plots with SIGNIFICANTLY ENHANCED FONTS for reviewer concern #5
plt.style.use('ggplot')
plt.rcParams.update({
    'font.size': 24,           # Increased from 20 (was 16, was 12)
    'axes.titlesize': 30,      # Increased from 26 (was 20, was 15)  
    'axes.labelsize': 26,      # Increased from 22 (was 18, was 12)
    'xtick.labelsize': 22,     # Increased from 18 (was 14, was 10)
    'ytick.labelsize': 22,     # Increased from 18 (was 14, was 10)
    'legend.fontsize': 22,     # Increased from 18 (was 14, was 11)
    'figure.titlesize': 32,    # Increased from 28 (was 22, was 16)
    'figure.dpi': 300,         # High DPI for crisp text
    'savefig.dpi': 300,        # High DPI saving
    'savefig.bbox': 'tight'    # Tight bounding box
})
sns.set(font_scale=2.2)        # Increased from 1.8 (was 1.4, was 1.1)
sns.set_style("whitegrid")

# Define color maps for different plots
CMAP_IMPROVEMENT = "YlOrRd"  # Yellow-Orange-Red for improvement factors
CMAP_EFFICIENCY = "YlGnBu"   # Yellow-Green-Blue for efficiency metrics
CMAP_TIME = "RdYlGn_r"       # Reversed Red-Yellow-Green for time (red=slower)

def load_data(results_dir):
    """Load and preprocess the results data"""
    csv_path = os.path.join(results_dir, "sequence_scaling_results.csv")
    
    if not os.path.exists(csv_path):
        print(f"Error: Results file not found at {csv_path}")
        return None
    
    # Load the data
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Check if dataframe is empty
    if df.empty:
        print("Error: Empty results file")
        return None
    
    # Clean up data types
    if 'sequence_size' in df.columns:
        # Handle NaN values if any exist
        if df['sequence_size'].isna().any():
            # Try to use target_window_size if available
            if 'target_window_size' in df.columns:
                df.loc[df['sequence_size'].isna(), 'sequence_size'] = df.loc[df['sequence_size'].isna(), 'target_window_size']
                print(f"Fixed NaN values in sequence_size using target_window_size")
        
        # Convert to float then int
        df['sequence_size'] = pd.to_numeric(df['sequence_size'], errors='coerce')
        # Only convert non-NaN values to int
        mask = ~df['sequence_size'].isna()
        df.loc[mask, 'sequence_size'] = df.loc[mask, 'sequence_size'].astype(int)
    
    # Create the data_type column combining RNG type and processed state
    df['data_type'] = df['rng_type'] + '_' + df['processed']
    
    # Add efficiency metric if not already present
    if 'efficiency' not in df.columns:
        if 'improvement_factor' in df.columns and 'training_time' in df.columns:
            df['efficiency'] = df['improvement_factor'] / df['training_time']
            print("Added efficiency metric (improvement factor per second)")
    
    print(f"Loaded data with {len(df)} rows")
    print(f"RNG types: {df['rng_type'].unique().tolist()}")
    print(f"Models: {df['model_type'].unique().tolist()}")
    print(f"Sequence sizes: {sorted(df['sequence_size'].dropna().unique().tolist())}")
    print(f"Data types: {df['data_type'].unique().tolist()}")
    
    return df

def create_improvement_heatmap_by_model(df, output_dir):
    """
    Create heatmaps showing improvement factors by model and sequence size for each data type
    """
    print("Creating improvement heatmaps by model and sequence size...")
    # Create output directory
    heatmap_dir = os.path.join(output_dir, "model_data_heatmaps")
    os.makedirs(heatmap_dir, exist_ok=True)
    
    # Get unique model types, sequence sizes, and data types
    model_types = sorted(df['model_type'].unique())
    seq_sizes = sorted(df['sequence_size'].dropna().unique())
    data_types = sorted(df['data_type'].unique())
    
    # Calculate consistent model ordering based on overall performance across all data types
    # This ensures consistent y-axis ordering for side-by-side comparison
    overall_pivot = pd.pivot_table(
        df, 
        values='improvement_factor',
        index='model_type', 
        columns='data_type',
        aggfunc='mean'
    )
    overall_means = overall_pivot.mean(axis=1)
    consistent_model_order = overall_means.sort_values(ascending=False).index.tolist()
    
    # Create a pivot table for each data type
    for data_type in data_types:
        # Filter the data for the current data type
        data = df[df['data_type'] == data_type].copy()
        
        if len(data) == 0:
            print(f"No data for {data_type}, skipping")
            continue
        
        # Create a pivot table with model types as rows and sequence sizes as columns
        pivot = pd.pivot_table(
            data, 
            values='improvement_factor',
            index='model_type', 
            columns='sequence_size',
            aggfunc='mean'
        )
        
        # Apply consistent ordering based on overall performance
        # Only include models that exist in this specific data type
        available_models = [model for model in consistent_model_order if model in pivot.index]
        pivot = pivot.loc[available_models]
        
        # Create the heatmap
        fig, ax = plt.figure(figsize=(16, 12)), plt.gca()
        
        # Determine vmax dynamically based on the 95th percentile value
        vmax = np.percentile(pivot.values.flatten(), 95)
        
        sns.heatmap(
            pivot, 
            annot=True, 
            fmt=".2f", 
            cmap=CMAP_IMPROVEMENT,
            linewidths=0.5,
            ax=ax,
            vmin=0,
            vmax=vmax,
            cbar_kws={'label': 'Improvement Factor'}
        )
        
        plt.title(f'Improvement Factor by Model and Sequence Size\n{data_type}', fontsize=22)
        plt.tight_layout()
        
        # Save the figure
        filename = f"improvement_heatmap_{data_type}.png"
        filepath = os.path.join(heatmap_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"Saved {filepath}")
        plt.close()

def create_model_performance_heatmaps(df, output_dir):
    """
    Create heatmaps showing performance of all models by RNG type and processing type
    """
    print("Creating model performance heatmaps by RNG type...")
    # Create output directory
    heatmap_dir = os.path.join(output_dir, "rng_model_heatmaps")
    os.makedirs(heatmap_dir, exist_ok=True)
    
    # Get unique RNG types and processing types
    rng_types = sorted(df['rng_type'].unique())
    processing_types = sorted(df['processed'].unique())
    
    # Create aggregated performance for each model by RNG type
    for rng_type in rng_types:
        # Filter data for this RNG type
        rng_data = df[df['rng_type'] == rng_type].copy()
        
        if len(rng_data) == 0:
            print(f"No data for {rng_type}, skipping")
            continue
        
        # Aggregate data by model and processing type
        for processed in processing_types:
            # Filter by processing type
            data = rng_data[rng_data['processed'] == processed].copy()
            
            if len(data) == 0:
                print(f"No data for {rng_type}_{processed}, skipping")
                continue
            
            # Create a pivot table with model types as rows and sequence sizes as columns
            pivot = pd.pivot_table(
                data, 
                values='improvement_factor',
                index='model_type', 
                columns='sequence_size',
                aggfunc='mean'
            )
            
            # Sort rows by average performance
            row_means = pivot.mean(axis=1)
            pivot = pivot.loc[row_means.sort_values(ascending=False).index]
            
            # Create the heatmap
            fig, ax = plt.figure(figsize=(16, 12)), plt.gca()
            
            # Determine vmax dynamically 
            vmax = np.percentile(pivot.values.flatten(), 95)
            
            sns.heatmap(
                pivot, 
                annot=True, 
                fmt=".2f", 
                cmap=CMAP_IMPROVEMENT,
                linewidths=0.5,
                ax=ax,
                vmin=0,
                vmax=vmax,
                cbar_kws={'label': 'Improvement Factor'}
            )
            
            title = f'Model Performance on {rng_type} ({processed})'
            plt.title(title, fontsize=22)
            plt.tight_layout()
            
            # Save the figure
            filename = f"model_performance_{rng_type}_{processed}.png"
            filepath = os.path.join(heatmap_dir, filename)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Saved {filepath}")
            plt.close()
        
        # Create an overall heatmap for this RNG type combining processing types
        overall_pivot = pd.pivot_table(
            rng_data, 
            values='improvement_factor',
            index='model_type', 
            columns=['processed', 'sequence_size'],
            aggfunc='mean'
        )
        
        # Sort rows by average performance
        row_means = overall_pivot.mean(axis=1)
        overall_pivot = overall_pivot.loc[row_means.sort_values(ascending=False).index]
        
        # Create the heatmap
        fig, ax = plt.figure(figsize=(20, 12)), plt.gca()
        
        # Determine vmax dynamically 
        vmax = np.percentile(overall_pivot.values.flatten(), 95)
        
        sns.heatmap(
            overall_pivot, 
            annot=True, 
            fmt=".2f", 
            cmap=CMAP_IMPROVEMENT,
            linewidths=0.5,
            ax=ax,
            vmin=0,
            vmax=vmax,
            cbar_kws={'label': 'Improvement Factor'}
        )
        
        title = f'Model Performance on {rng_type} (All Processing Types)'
        plt.title(title, fontsize=22)
        plt.tight_layout()
        
        # Save the figure
        filename = f"model_performance_{rng_type}_combined.png"
        filepath = os.path.join(heatmap_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"Saved {filepath}")
        plt.close()

def create_training_time_plots(df, output_dir):
    """
    Create training time plots for different models, RNG types, and sequence sizes
    """
    print("Creating training time plots...")
    # Create output directory
    time_dir = os.path.join(output_dir, "training_time_plots")
    os.makedirs(time_dir, exist_ok=True)
    
    # Get unique values
    model_types = sorted(df['model_type'].unique())
    rng_types = sorted(df['rng_type'].unique())
    seq_sizes = sorted(df['sequence_size'].dropna().unique())
    
    # 1. Training time by model type for each sequence size
    for seq_size in seq_sizes:
        # Filter data for this sequence size
        data = df[df['sequence_size'] == seq_size].copy()
        
        if len(data) == 0:
            print(f"No data for sequence size {seq_size}, skipping")
            continue
        
        # Aggregate data by model type
        model_times = data.groupby('model_type')['training_time'].mean().sort_values(ascending=False)
        
        # Create bar plot
        fig, ax = plt.figure(figsize=(18, 10)), plt.gca()
        
        bars = model_times.plot(kind='bar', ax=ax, color='skyblue', edgecolor='black')
        
        # Add value labels on top of each bar
        for i, v in enumerate(model_times):
            ax.text(i, v + 0.1*v, f"{v:.1f}s", ha='center', fontsize=18)
        
        plt.title(f'Training Time by Model Type (Sequence Size: {seq_size})', fontsize=22)
        plt.ylabel('Training Time (seconds)', fontsize=16)
        plt.xlabel('Model Type', fontsize=16)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        # Save the figure
        filename = f"training_time_by_model_seq{seq_size}.png"
        filepath = os.path.join(time_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"Saved {filepath}")
        plt.close()
    
    # 2. Training time by RNG type for each model
    for model in model_types:
        # Filter data for this model
        data = df[df['model_type'] == model].copy()
        
        if len(data) == 0:
            print(f"No data for model {model}, skipping")
            continue
        
        # Create a pivot table with RNG types as rows and sequence sizes as columns
        pivot = pd.pivot_table(
            data, 
            values='training_time',
            index='rng_type', 
            columns='sequence_size',
            aggfunc='mean'
        )
        
        # Create the heatmap
        fig, ax = plt.figure(figsize=(12, 6)), plt.gca()
        
        sns.heatmap(
            pivot, 
            annot=True, 
            fmt=".1f", 
            cmap=CMAP_TIME,
            linewidths=0.5,
            ax=ax,
            cbar_kws={'label': 'Training Time (seconds)'}
        )
        
        plt.title(f'Training Time for {model} by RNG Type and Sequence Size', fontsize=22)
        plt.tight_layout()
        
        # Save the figure
        filename = f"training_time_{model}.png"
        filepath = os.path.join(time_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"Saved {filepath}")
        plt.close()
    
    # 3. Scatter plot: Training Time vs Improvement Factor
    fig, ax = plt.figure(figsize=(14, 10)), plt.gca()
    
    # Create a color mapping for model types
    model_colors = dict(zip(model_types, sns.color_palette("tab20", len(model_types))))
    
    # Create scatter plot grouping by sequence size
    for seq_size in seq_sizes:
        # Filter data for this sequence size
        data = df[df['sequence_size'] == seq_size].copy()
        
        if len(data) == 0:
            continue
        
        # Create scatter plot
        for model in model_types:
            model_data = data[data['model_type'] == model]
            if len(model_data) == 0:
                continue
                
            plt.scatter(
                model_data['training_time'],
                model_data['improvement_factor'],
                s=100,  # Size of points
                alpha=0.7,
                label=f"{model} (size={seq_size})" if model_data.iloc[0].name == data[data['model_type'] == model].iloc[0].name else "",
                color=model_colors[model],
                marker='o' if seq_size == seq_sizes[0] else 
                       's' if seq_size == seq_sizes[1] else
                       '^' if seq_size == seq_sizes[2] else
                       'D'
            )
    
    plt.xscale('log')
    plt.yscale('log')
    plt.grid(True, which="both", ls="--", alpha=0.3)
    plt.xlabel('Training Time (seconds)', fontsize=16)
    plt.ylabel('Improvement Factor', fontsize=16)
    plt.title('Training Time vs Improvement Factor for Different Models', fontsize=22)
    
    # Legend for models
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys(), loc='upper right', bbox_to_anchor=(1.15, 1), 
               fontsize=18, frameon=True, facecolor='white', edgecolor='black')
    
    plt.tight_layout()
    
    # Save the figure
    filename = "training_time_vs_improvement.png"
    filepath = os.path.join(time_dir, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"Saved {filepath}")
    plt.close()
    
    # 4. Create an efficiency plot (improvement factor / training time)
    # For each model at each sequence size
    for seq_size in seq_sizes:
        # Filter data for this sequence size
        data = df[df['sequence_size'] == seq_size].copy()
        
        if len(data) == 0:
            print(f"No data for sequence size {seq_size}, skipping")
            continue
        
        # Calculate efficiency if not already present
        if 'efficiency' not in data.columns:
            data['efficiency'] = data['improvement_factor'] / data['training_time']
        
        # Aggregate data by model type
        model_efficiency = data.groupby('model_type')['efficiency'].mean().sort_values(ascending=False)
        
        # Create enhanced color palette for different model types
        model_colors = {
            'lstm': '#FF6B35',         # Orange Red
            'gru': '#F7931E',          # Orange
            'bilstm': '#FFD23F',       # Yellow
            'conv1d': '#06D6A0',       # Teal
            'dilated_conv': '#073B4C', # Dark Blue
            'tcn': '#118AB2',          # Blue
            'resnet': '#7209B7',       # Purple
            'cnn_lstm': '#F72585',     # Pink
            'attention_rnn': '#4361EE', # Blue Violet
            'cnn_transformer': '#3A0CA3', # Dark Violet
            'memory_rnn': '#B5179E',   # Magenta
            'transformer': '#7209B7',  # Purple
            'enhanced_transformer': '#480CA8', # Indigo
            'binary_pattern_cnn': '#560BAD', # Dark Purple
            'hybrid_rng_predictor': '#A663CC' # Light Purple
        }
        
        # Get colors for the models in order
        colors = [model_colors.get(model, '#808080') for model in model_efficiency.index]
        
        # Create bar plot with enhanced colors
        fig, ax = plt.figure(figsize=(18, 10)), plt.gca()
        
        bars = model_efficiency.plot(kind='bar', ax=ax, color=colors, edgecolor='black', linewidth=2)
        
        # Add value labels on top of each bar
        for i, v in enumerate(model_efficiency):
            ax.text(i, v + 0.1*v, f"{v:.3f}", ha='center', fontsize=18)
        
        plt.title(f'Efficiency (Improvement/Time) by Model Type (Sequence Size: {seq_size})', fontsize=22)
        plt.ylabel('Efficiency (improvement/second)', fontsize=16)
        plt.xlabel('Model Type', fontsize=16)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        # Save the figure
        filename = f"efficiency_by_model_seq{seq_size}.png"
        filepath = os.path.join(time_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"Saved {filepath}")
        plt.close()

def create_available_data_analysis(df, results_dir, output_dir):
    """
    Analyze available data files vs. what has been analyzed
    """
    print("Analyzing available data files...")
    # Create output directory
    data_dir = os.path.join(output_dir, "data_analysis")
    os.makedirs(data_dir, exist_ok=True)
    
    # Locate the Data directory relative to results_dir
    base_dir = os.path.dirname(results_dir)
    data_root = os.path.join(base_dir, "Data")
    
    if not os.path.exists(data_root):
        print(f"Data directory not found at {data_root}, skipping data analysis")
        return
    
    # Find all data files
    all_files = []
    rng_types = ["PRNG", "QRNG", "CS-PRNG"]
    processing_types = ["PP", "UP"]
    
    for rng in rng_types:
        for proc in processing_types:
            dir_path = os.path.join(data_root, rng, proc)
            if not os.path.exists(dir_path):
                continue
                
            files = [f for f in os.listdir(dir_path) if f.endswith('.txt') or f.endswith('.dat')]
            for file in files:
                all_files.append({
                    'rng_type': rng,
                    'processed': proc,
                    'filename': file,
                    'path': os.path.join(dir_path, file)
                })
    
    # Convert to dataframe
    file_df = pd.DataFrame(all_files)
    
    if len(file_df) == 0:
        print("No data files found in the Data directory")
        return
    
    # Extract dataset names from results
    analyzed_datasets = df['dataset'].unique()
    
    # Mark files as analyzed or not
    file_df['analyzed'] = file_df['filename'].apply(lambda x: any(dataset in x for dataset in analyzed_datasets))
    
    # Create a report
    report = [
        "# Data Files Analysis Report",
        f"Total data files found: {len(file_df)}",
        f"Files analyzed in sequence_scaling_results.csv: {file_df['analyzed'].sum()}",
        f"Files not yet analyzed: {len(file_df) - file_df['analyzed'].sum()}",
        "\n## Files by RNG and Processing Type",
    ]
    
    # Count by RNG and Processing type
    counts = file_df.groupby(['rng_type', 'processed']).size()
    analyzed_counts = file_df[file_df['analyzed']].groupby(['rng_type', 'processed']).size()
    
    for (rng, proc), count in counts.items():
        analyzed = analyzed_counts.get((rng, proc), 0)
        report.append(f"- {rng}/{proc}: {analyzed} of {count} files analyzed ({analyzed/count*100:.1f}%)")
    
    # Add list of unanalyzed files
    report.append("\n## Files Not Yet Analyzed")
    
    unanalyzed = file_df[~file_df['analyzed']]
    for _, row in unanalyzed.iterrows():
        report.append(f"- {row['rng_type']}/{row['processed']}/{row['filename']}")
    
    # Write the report
    report_path = os.path.join(data_dir, "data_analysis_report.md")
    with open(report_path, 'w') as f:
        f.write("\n".join(report))
        
    print(f"Saved data analysis report to {report_path}")
    
    # Create a visualization of analyzed vs unanalyzed files
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # Plot 1: Analyzed vs Unanalyzed by RNG Type
    by_rng = pd.crosstab(file_df['rng_type'], file_df['analyzed'])
    # Handle cases where we might have only one column (all analyzed or all unanalyzed)
    if len(by_rng.columns) == 1:
        if by_rng.columns[0] == False:
            by_rng.columns = ['Unanalyzed']
        else:
            by_rng.columns = ['Analyzed']
    else:
        by_rng.columns = ['Unanalyzed', 'Analyzed']
    
    colors = ['lightgray', 'lightgreen'] if len(by_rng.columns) == 2 else (['lightgray'] if 'Unanalyzed' in by_rng.columns else ['lightgreen'])
    by_rng.plot(kind='bar', stacked=True, ax=axes[0], color=colors)
    axes[0].set_title('Data Files by RNG Type', fontsize=18)
    axes[0].set_ylabel('Number of Files', fontsize=16)
    axes[0].set_xlabel('RNG Type', fontsize=16)
    
    # Plot 2: Analyzed vs Unanalyzed by Processing Type
    by_proc = pd.crosstab([file_df['rng_type'], file_df['processed']], file_df['analyzed'])
    # Handle cases where we might have only one column (all analyzed or all unanalyzed)
    if len(by_proc.columns) == 1:
        if by_proc.columns[0] == False:
            by_proc.columns = ['Unanalyzed']
        else:
            by_proc.columns = ['Analyzed']
    else:
        by_proc.columns = ['Unanalyzed', 'Analyzed']
    
    colors = ['lightgray', 'lightgreen'] if len(by_proc.columns) == 2 else (['lightgray'] if 'Unanalyzed' in by_proc.columns else ['lightgreen'])
    by_proc.plot(kind='bar', stacked=True, ax=axes[1], color=colors)
    axes[1].set_title('Data Files by RNG and Processing Type', fontsize=18)
    axes[1].set_ylabel('Number of Files', fontsize=16)
    axes[1].set_xlabel('RNG Type / Processing', fontsize=16)
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    # Save the figure
    viz_path = os.path.join(data_dir, "data_files_analysis.png")
    plt.savefig(viz_path, dpi=300, bbox_inches='tight')
    print(f"Saved data files analysis visualization to {viz_path}")
    plt.close()

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Create specialized plots for sequence scaling analysis")
    parser.add_argument('--results-dir', type=str, 
                        default='/home/rithvik/Documents/ThesisWork/Work_QRNG_latest/sequence_scaling_results',
                        help='Directory containing sequence scaling results')
    parser.add_argument('--output-dir', type=str, 
                        default='/home/rithvik/Documents/ThesisWork/Work_QRNG_latest/plots/specialized_plots',
                        help='Directory to save the plots')
    
    args = parser.parse_args()
    
    print(f"Results directory: {args.results_dir}")
    print(f"Output directory: {args.output_dir}")
    
    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load the data
    df = load_data(args.results_dir)
    
    if df is None:
        print("Failed to load data. Exiting.")
        return
    
    # Create the plots
    create_improvement_heatmap_by_model(df, args.output_dir)
    create_model_performance_heatmaps(df, args.output_dir)
    create_training_time_plots(df, args.output_dir)
    create_available_data_analysis(df, args.results_dir, args.output_dir)
    
    print(f"All plots have been generated and saved to {args.output_dir}")

if __name__ == "__main__":
    main()