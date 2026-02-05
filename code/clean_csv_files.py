#!/usr/bin/env python3
"""
Clean CSV files to remove entries for deleted quantum data files.
This script removes all entries for: BBS.dat, rng_18_0989.txt, rng_18_0996.txt
"""

import pandas as pd
import os

def clean_csv_file(file_path):
    """Clean a CSV file by removing entries for deleted files."""
    print(f"\nProcessing: {file_path}")
    
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return
    
    # Read the CSV
    try:
        df = pd.read_csv(file_path)
        original_count = len(df)
        print(f"Original entries: {original_count}")
        
        # Files to remove
        files_to_remove = ['BBS.dat', 'rng_18_0989.txt', 'rng_18_0996.txt']
        
        # Check if there's a filename column (different CSV files may have different column names)
        filename_col = None
        possible_cols = ['filename', 'file', 'dataset', 'Dataset', 'Filename']
        for col in possible_cols:
            if col in df.columns:
                filename_col = col
                break
        
        if filename_col is None:
            # Try to find a column that contains file names
            for col in df.columns:
                if any(bad_file in str(df[col].iloc[0]) for bad_file in files_to_remove if len(df) > 0):
                    filename_col = col
                    break
        
        if filename_col is None:
            print(f"Could not identify filename column in {file_path}")
            print(f"Available columns: {list(df.columns)}")
            return
        
        print(f"Using filename column: {filename_col}")
        
        # Count entries to be removed
        entries_to_remove = df[df[filename_col].isin(files_to_remove)]
        removed_count = len(entries_to_remove)
        
        if removed_count > 0:
            print(f"Entries to remove: {removed_count}")
            print(f"Files being removed: {entries_to_remove[filename_col].unique().tolist()}")
            
            # Remove the entries
            df_cleaned = df[~df[filename_col].isin(files_to_remove)]
            
            # Create backup
            backup_path = file_path + '.backup'
            df.to_csv(backup_path, index=False)
            print(f"Backup created: {backup_path}")
            
            # Save cleaned version
            df_cleaned.to_csv(file_path, index=False)
            final_count = len(df_cleaned)
            print(f"Final entries: {final_count} (removed {original_count - final_count})")
        else:
            print("No entries found for deleted files")
            
    except Exception as e:
        print(f"Error processing {file_path}: {e}")

def main():
    """Clean all relevant CSV files."""
    print("Cleaning CSV files to remove entries for deleted quantum data files:")
    print("- BBS.dat")
    print("- rng_18_0989.txt") 
    print("- rng_18_0996.txt")
    
    # List of CSV files to clean
    csv_files = [
        'sequence_scaling_results/sequence_scaling_results.csv',
        'sequence_scaling_results/summary_by_model_and_size.csv',
        'sequence_scaling_results/summary_by_sequence_size.csv'
    ]
    
    for csv_file in csv_files:
        clean_csv_file(csv_file)
    
    print("\n=== CSV Cleaning Complete ===")
    print("Next steps:")
    print("1. Re-run sequence_scaling_evaluator_OLD.py to regenerate journal plots")
    print("2. Update manuscript statistics (33→30 datasets)")
    print("3. Review and update conclusions")

if __name__ == "__main__":
    main()
