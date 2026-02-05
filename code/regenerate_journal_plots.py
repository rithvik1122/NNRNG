#!/usr/bin/env python3
"""
Regenerate journal plots after CSV cleaning.
This script reads the cleaned sequence_scaling_results.csv and regenerates the journal plots.
"""

import pandas as pd
import os
import sys

# Import the plotting function from the main script
sys.path.append('.')
from sequence_scaling_evaluator_OLD import generate_sequence_scaling_plots

def main():
    """Regenerate journal plots from cleaned CSV data."""
    print("Regenerating journal plots from cleaned data...")
    
    # Read the cleaned CSV file
    csv_path = "sequence_scaling_results/sequence_scaling_results.csv"
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found!")
        return
    
    # Load the data
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} entries from cleaned CSV")
    
    # Show dataset counts
    dataset_counts = df['dataset'].value_counts()
    print(f"\nDataset distribution:")
    for dataset, count in dataset_counts.items():
        print(f"  {dataset}: {count} entries")
    
    # Create journal plots directory
    journal_plots_dir = "sequence_scaling_results/journal_plots"
    os.makedirs(journal_plots_dir, exist_ok=True)
    
    # Generate the plots
    try:
        generate_sequence_scaling_plots(df, journal_plots_dir)
        print(f"\n✅ Successfully regenerated journal plots in {journal_plots_dir}")
        
        # List generated files
        plot_files = [f for f in os.listdir(journal_plots_dir) if f.endswith(('.pdf', '.png'))]
        print(f"\nGenerated {len(plot_files)} plot files:")
        for plot_file in sorted(plot_files):
            print(f"  {plot_file}")
            
    except Exception as e:
        print(f"❌ Error generating plots: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
