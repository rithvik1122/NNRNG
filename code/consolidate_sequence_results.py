#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Sequence Scaling Results Consolidator

This script recursively searches the sequence_scaling_results directory
for individual CSV metrics files, and combines them into a single
comprehensive CSV file for unified analysis.

It handles various filename patterns and extracts sequence size information
from filenames when not explicitly present in the CSV data.
"""

import os
import sys
import pandas as pd
import glob
import re
import argparse
from pathlib import Path

def find_all_metrics_files(base_dir):
    """Find all metrics CSV files in the results directory"""
    metrics_files = []
    
    # Use glob to recursively find all metrics files
    metrics_pattern = os.path.join(base_dir, "**", "*_metrics.csv")
    metrics_files = glob.glob(metrics_pattern, recursive=True)
    
    print(f"Found {len(metrics_files)} individual metrics files")
    return metrics_files

def extract_sequence_size_from_filename(filename):
    """Extract the sequence size from a filename"""
    # Extract from standard format pattern (e.g., _10000_sequences_span24_)
    seq_pattern = r'_(\d+)_(?:sequences|targetwindows|seq|windows)_'
    match = re.search(seq_pattern, filename)
    
    if match:
        return int(match.group(1))
    
    # Try alternative patterns
    alt_pattern = r'_seq(\d+)_'
    match = re.search(alt_pattern, filename)
    
    if match:
        return int(match.group(1))

    # Try with just the number pattern
    num_pattern = r'_(\d+)_'
    match = re.search(num_pattern, filename)
    
    if match:
        return int(match.group(1))
    
    # Return None if no pattern matches
    return None

def load_and_process_metrics_file(file_path):
    """Load a metrics file and ensure all required fields are present"""
    try:
        df = pd.read_csv(file_path)
        
        # Skip empty files
        if df.empty:
            print(f"Skipping empty file: {file_path}")
            return None
        
        # Extract sequence size from filename if not in the data
        if 'sequence_size' not in df.columns or pd.isna(df['sequence_size'].iloc[0]):
            filename = os.path.basename(file_path)
            sequence_size = extract_sequence_size_from_filename(filename)
            
            if sequence_size:
                df['sequence_size'] = sequence_size
                print(f"Extracted sequence size {sequence_size} from filename: {filename}")
            else:
                # Try to extract from target_window_size if available
                if 'target_window_size' in df.columns and not pd.isna(df['target_window_size'].iloc[0]):
                    df['sequence_size'] = df['target_window_size']
                    print(f"Using target_window_size as sequence_size for: {filename}")
                else:
                    print(f"WARNING: Could not determine sequence size for: {filename}")
        
        # Calculate efficiency if not present
        if 'efficiency' not in df.columns and 'improvement_factor' in df.columns and 'training_time' in df.columns:
            df['efficiency'] = df['improvement_factor'] / df['training_time']
        
        return df
    
    except Exception as e:
        print(f"Error processing file {file_path}: {str(e)}")
        return None

def consolidate_results(base_dir, output_file):
    """Consolidate all individual metrics files into a single CSV"""
    metrics_files = find_all_metrics_files(base_dir)
    all_results = []
    
    for file_path in metrics_files:
        df = load_and_process_metrics_file(file_path)
        if df is not None:
            all_results.append(df)
    
    if not all_results:
        print("No valid results found to consolidate")
        return False
    
    # Combine all results
    consolidated_df = pd.concat(all_results, ignore_index=True)
    
    # Remove duplicate entries
    columns_to_check = ['dataset', 'rng_type', 'processed', 'model_type', 'sequence_size']
    columns_to_check = [col for col in columns_to_check if col in consolidated_df.columns]
    
    if columns_to_check:
        # Keep the most recent entry (based on date if available)
        if 'date' in consolidated_df.columns:
            consolidated_df = consolidated_df.sort_values('date').drop_duplicates(
                subset=columns_to_check, keep='last')
        else:
            consolidated_df = consolidated_df.drop_duplicates(subset=columns_to_check, keep='last')
    
    # Save the consolidated results
    consolidated_df.to_csv(output_file, index=False)
    
    print(f"Consolidated {len(consolidated_df)} results into {output_file}")
    print(f"RNG types: {consolidated_df['rng_type'].unique().tolist()}")
    print(f"Model types: {consolidated_df['model_type'].unique().tolist()}")
    
    if 'sequence_size' in consolidated_df.columns:
        print(f"Sequence sizes: {sorted(consolidated_df['sequence_size'].unique().tolist())}")
    
    return True

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Consolidate sequence scaling results into a single CSV file")
    parser.add_argument('--results-dir', type=str, 
                        default='/home/rithvik/Documents/ThesisWork/Work_QRNG_latest/sequence_scaling_results',
                        help='Directory containing sequence scaling results')
    parser.add_argument('--output-file', type=str, 
                        default=None,
                        help='Output file name (defaults to sequence_scaling_results.csv in the results directory)')
    
    args = parser.parse_args()
    
    if args.output_file is None:
        args.output_file = os.path.join(args.results_dir, "sequence_scaling_results.csv")
    
    print(f"Consolidating results from: {args.results_dir}")
    print(f"Output file: {args.output_file}")
    
    success = consolidate_results(args.results_dir, args.output_file)
    
    if success:
        print("\nResults consolidated successfully! You can now run unified_sequence_analysis.py for visualizations.")
    else:
        print("\nFailed to consolidate results. Please check the error messages above.")

if __name__ == "__main__":
    main()