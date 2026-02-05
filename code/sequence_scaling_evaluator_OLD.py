#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Sequence Scaling RNG Evaluator

This script is a modified version of alternative_rng_evaluator.py specifically designed for 
evaluating the impact of training sequence size on RNG predictability assessment.

It evaluates different types of random number generators:
- Quantum Random Number Generator (QRNG)
- Pseudo-Random Number Generator (PRNG)
- Cryptographically Secure Pseudo-Random Number Generator (CS-PRNG)

Key differences from the original evaluator:
1. Tests multiple sequence sizes (1000, 10000, 100000, 1000000) instead of a fixed size
2. Tracks computational resources and timing for each sequence size
3. Generates publication-ready figures without titles for journal articles
4. Creates comparison plots showing the relationship between sequence size and performance

Research question: How does the number of training sequences affect the ability to
detect patterns in different RNG types? What is the computational cost-benefit trade-off?
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm
from datetime import datetime
import seaborn as sns
import logging
import time
import psutil
import math
from pathlib import Path

# Import our custom models
from alternative_nn_architectures import get_model_by_name

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler("sequence_scaling_evaluation.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Default data directories
DATA_DIR = "/home/rithvik/Documents/ThesisWork/Work_QRNG_latest/Data"
QRNG_DIR = os.path.join(DATA_DIR, "QRNG")
PRNG_DIR = os.path.join(DATA_DIR, "PRNG")
CS_PRNG_DIR = os.path.join(DATA_DIR, "CS-PRNG")
RESULTS_DIR = "sequence_scaling_results"  # Different directory for sequence scaling results

# Define sequence sizes to test
SEQUENCE_SIZES = [1000, 10000, 100000, 1000000]

# Removing the calculate_dynamic_span function as it's unnecessary

def get_memory_usage():
    """Get current memory usage in MB"""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)  # Convert to MB

def format_time(seconds):
    """Format time in seconds to a human-readable format"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"

class EnhancedBitStreamDataset(Dataset):
    """Enhanced dataset class for bit stream data that handles various formats"""
    def __init__(self, file_path, span=24, max_sequences=None):
        """
        Args:
            file_path (str): Path to bit stream file
            span (int): Number of 8-bit sequences to use as input
            max_sequences (int, optional): Maximum number of sequences to process
        """
        self.file_path = file_path
        self.span = span
        self.seq_length = (span+1) * 8
        
        logger.info(f"Loading data from {file_path}")
        self.bit_stream = self.load_bit_stream(file_path)
        
        logger.info(f"Total length of bit stream: {len(self.bit_stream)}")
        logger.info(f"First 50 bits: {self.bit_stream[:50]}")
        
        # Process data
        self.process_data(max_sequences)
    
    def load_bit_stream(self, file_path):
        """
        Load bit stream from file, handling different formats
        """
        file_ext = os.path.splitext(file_path)[1].lower()
        
        # For binary files
        if file_ext == '.dat':
            try:
                with open(file_path, 'rb') as f:
                    binary_data = f.read()
                # Convert binary data to a string of 0s and 1s
                bit_stream = ''.join([format(b, '08b') for b in binary_data])
                return bit_stream
            except Exception as e:
                logger.error(f"Error reading binary file: {str(e)}")
                # Try regular text mode as fallback
                pass
        
        # For text files
        try:
            with open(file_path, 'r') as f:
                content = f.read()
            
            # Clean the content to extract only 0s and 1s
            cleaned_content = ''
            for char in content:
                if char == '0':
                    cleaned_content += '0'
                elif char == '1':
                    cleaned_content += '1'
            
            # If no valid bits were found, try another approach
            if not cleaned_content:
                # Try to handle scientific notation or other formats
                lines = content.strip().split('\n')
                for line in lines:
                    try:
                        # Try to convert to float first (for scientific notation)
                        value = float(line)
                        # Then convert to 0 or 1
                        if value > 0.5:
                            cleaned_content += '1'
                        else:
                            cleaned_content += '0'
                    except ValueError:
                        # Skip lines that can't be parsed
                        continue
            
            return cleaned_content
            
        except Exception as e:
            logger.error(f"Error reading file: {str(e)}")
            return ""
    
    def process_data(self, max_sequences=None):
        """Process bit stream into input/output sequences"""
        if not self.bit_stream or len(self.bit_stream) < self.seq_length:
            logger.warning(f"Bit stream too short or empty: {len(self.bit_stream)} bits")
            self.input_seqs = np.array([])
            self.target_vals = np.array([])
            return
            
        sequences = []
        
        # Create sliding windows of bit sequences
        max_idx = min(len(self.bit_stream) - self.seq_length + 1, max_sequences or float('inf'))
        for i in range(int(max_idx)):
            sequences.append(self.bit_stream[i:i+self.seq_length])
        
        # Split into input and target sequences
        self.input_seqs = []
        self.target_vals = []
        
        for seq in sequences:
            input_seq = seq[:self.span*8]
            target_seq = seq[self.span*8:]
            
            # Process input sequence - convert to integers
            try:
                bits = np.array([int(b) for b in input_seq], dtype=int)
                reshaped = bits.reshape(self.span, 8)
                integers = []
                
                for group in reshaped:
                    binary_str = ''.join(map(str, group))
                    integers.append(int(binary_str, 2))
                
                self.input_seqs.append(integers)
                
                # Process target bits - convert to integer (0-255)
                target_int = int(target_seq, 2)
                self.target_vals.append(target_int)
            except Exception as e:
                # Skip sequences with parsing errors
                continue
        
        self.input_seqs = np.array(self.input_seqs, dtype=float) / 256.0  # Normalize by dividing by 256
        self.target_vals = np.array(self.target_vals, dtype=int)
        
        logger.info(f"Number of sequences: {len(self.input_seqs)}")
        logger.info(f"Input shape: {self.input_seqs.shape}")
        logger.info(f"Target shape: {self.target_vals.shape}")
    
    def __len__(self):
        return len(self.input_seqs)
    
    def __getitem__(self, idx):
        x = torch.FloatTensor(self.input_seqs[idx])
        y = self.target_vals[idx]
        return x, y

def find_rng_files(base_dir, rng_type=None, processed=None):
    """Find RNG files of a specific type or all types in the workspace"""
    files = []
    
    # If no specific RNG type is provided, search in all RNG type directories
    rng_types = [rng_type] if rng_type else ["QRNG", "PRNG", "CS-PRNG"]
    
    # Determine which processing folders to look in
    if processed is None:
        proc_folders = ["UP", "PP"]
    else:
        proc_folders = ["PP" if processed else "UP"]
    
    # Search in each RNG type and processing folder
    for rng_t in rng_types:
        for proc in proc_folders:
            path = os.path.join(base_dir, rng_t, proc)
            
            if os.path.exists(path):
                # Look for .txt files and .dat files (directly in directory or subdirectories)
                for root, _, file_list in os.walk(path):
                    for file in file_list:
                        if file.endswith('.txt') or file.endswith('.dat'):
                            files.append({
                                'path': os.path.join(root, file),
                                'rng_type': rng_t,
                                'processed': proc == "PP",
                                'name': file
                            })
    
    # Log summary of files found
    logger.info(f"Found {len(files)} RNG files: " + 
                f"{sum(1 for f in files if f['rng_type'] == 'QRNG')} QRNG, " +
                f"{sum(1 for f in files if f['rng_type'] == 'PRNG')} PRNG, " +
                f"{sum(1 for f in files if f['rng_type'] == 'CS-PRNG')} CS-PRNG")
    
    return files

def train_model(model, train_loader, val_loader=None, epochs=100, lr=0.001, 
                device=None, model_path=None, early_stop_patience=10):
    """Train the model with early stopping"""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    logger.info(f"Training on device: {device}")
    model = model.to(device)
    
    # Define loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # For early stopping
    best_val_loss = float('inf')
    patience_counter = 0
    
    # Metrics tracking
    train_losses = []
    train_accs = []
    val_losses = []
    val_accs = []
    
    # Training loop
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        # Use tqdm for progress bar
        train_iter = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        
        for inputs, targets in train_iter:
            inputs, targets = inputs.to(device), targets.to(device)
            
            # Zero the parameter gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            # Backward pass and optimize
            loss.backward()
            optimizer.step()
            
            # Calculate statistics
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
            
            # Update progress bar
            train_iter.set_postfix({
                'loss': loss.item(),
                'acc': 100 * correct / total
            })
        
        # Calculate epoch statistics
        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = 100 * correct / total
        train_losses.append(epoch_loss)
        train_accs.append(epoch_acc)
        
        logger.info(f"Epoch {epoch+1}/{epochs} - Train Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%")
        
        # Validation
        if val_loader:
            val_loss, val_acc = evaluate_model(model, val_loader, device, return_loss_acc=True)
            val_losses.append(val_loss)
            val_accs.append(val_acc)
            
            logger.info(f"Epoch {epoch+1}/{epochs} - Val Loss: {val_loss:.4f}, Accuracy: {val_acc:.2f}%")
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                
                # Save the best model
                if model_path:
                    torch.save(model.state_dict(), f"{model_path}_best.pt")
            else:
                patience_counter += 1
                if patience_counter >= early_stop_patience:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break
        
        # Save model after each epoch (optional)
        if model_path:
            torch.save(model.state_dict(), f"{model_path}_last.pt")
    
    # Save the final model
    if model_path:
        torch.save(model.state_dict(), f"{model_path}_final.pt")
    
    return {
        'train_losses': train_losses,
        'train_accs': train_accs,
        'val_losses': val_losses,
        'val_accs': val_accs,
        'epochs_completed': epoch + 1
    }

def evaluate_model(model, data_loader, device=None, return_loss_acc=False):
    """Evaluate the model and return accuracy metrics"""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = model.to(device)
    model.eval()
    
    correct = 0
    total = 0
    running_loss = 0.0
    all_predictions = []
    all_targets = []
    
    # No gradients needed for evaluation
    criterion = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            _, predicted = torch.max(outputs.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
            running_loss += loss.item() * inputs.size(0)
            
            # Store predictions and targets for further analysis
            all_predictions.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    
    # Calculate metrics
    accuracy = 100 * correct / total
    avg_loss = running_loss / len(data_loader.dataset)
    
    # Random guessing baseline (1/256 for 8-bit output)
    random_guess_acc = 1 / 256 * 100  # as percentage
    
    # Create confusion matrix (for top predictions)
    # Simplified version - just count matches
    prediction_matches = np.array(all_predictions) == np.array(all_targets)
    
    # Improvement factor over random guessing
    improvement_factor = accuracy / random_guess_acc
    
    logger.info(f"Test Accuracy: {accuracy:.2f}% (Random: {random_guess_acc:.2f}%)")
    logger.info(f"Improvement over random guessing: {improvement_factor:.2f}x")
    
    metrics = {
        'test_accuracy': accuracy,
        'test_loss': avg_loss,
        'random_guess_accuracy': random_guess_acc,
        'improvement_factor': improvement_factor,
        'prediction_matches': prediction_matches,
        'predictions': all_predictions,
        'targets': all_targets
    }
    
    if return_loss_acc:
        return avg_loss, accuracy
    
    return metrics

def generate_training_plot(metrics, title, save_path):
    """Generate a publication-quality plot showing training and validation metrics"""
    plt.figure(figsize=(12, 5))
    
    # Plot training & validation loss
    plt.subplot(1, 2, 1)
    plt.plot(metrics['train_losses'], label='Training Loss', linewidth=1.5)
    if metrics['val_losses']:
        plt.plot(metrics['val_losses'], label='Validation Loss', linewidth=1.5)
    # No title for journal quality
    plt.xlabel('Epoch', fontsize=11)
    plt.ylabel('Loss', fontsize=11)
    plt.legend(frameon=False, fontsize=10)
    plt.grid(True, alpha=0.3, linestyle='--')
    
    # Plot training & validation accuracy
    plt.subplot(1, 2, 2)
    plt.plot(metrics['train_accs'], label='Training Accuracy', linewidth=1.5)
    if metrics['val_accs']:
        plt.plot(metrics['val_accs'], label='Validation Accuracy', linewidth=1.5)
    
    # Add a horizontal line for random guessing (1/256 = ~0.39%)
    plt.axhline(y=1/256*100, color='r', linestyle='--', alpha=0.7, label='Random Guessing')
    
    # No title for journal quality
    plt.xlabel('Epoch', fontsize=11)
    plt.ylabel('Accuracy (%)', fontsize=11)
    plt.legend(frameon=False, fontsize=10)
    plt.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Training plot saved to {save_path}")

def generate_model_comparison_plots(results_df, output_dir):
    """Generate plots comparing different neural network architectures"""
    # Create grouped bar chart comparing models across RNG types
    plt.figure(figsize=(14, 10))
    
    # Group by model type and RNG type
    grouped = results_df.groupby(['model_type', 'rng_type', 'processed'])['improvement_factor'].mean().reset_index()
    
    # Create pivot table for plotting
    pivot_df = grouped.pivot_table(
        index='model_type',
        columns=['rng_type', 'processed'],
        values='improvement_factor'
    )
    
    # Plot
    ax = pivot_df.plot(kind='bar', figsize=(14, 8))
    plt.title('Model Performance by RNG Type')
    plt.ylabel('Improvement Factor over Random Guessing')
    plt.xlabel('Model Architecture')
    plt.axhline(y=1.0, color='r', linestyle='--', label='No Improvement (1.0x)')
    plt.grid(True, alpha=0.3)
    plt.legend(title='RNG Type')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'model_comparison_by_rng.png'))
    plt.close()
    
    # Heatmap of model performance for different RNG types
    plt.figure(figsize=(16, 12))
    heatmap_data = grouped.pivot_table(
        index='model_type', 
        columns=['rng_type', 'processed'], 
        values='improvement_factor'
    )
    sns.heatmap(heatmap_data, annot=True, fmt='.2f', cmap='YlGnBu')
    plt.title('Model Performance Heatmap (Improvement Factor)')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'model_performance_heatmap.png'))
    plt.close()
    
    # Boxplot showing variation in model performance
    plt.figure(figsize=(14, 8))
    sns.boxplot(x='model_type', y='improvement_factor', data=results_df)
    plt.title('Variation in Model Performance')
    plt.ylabel('Improvement Factor')
    plt.xlabel('Model Architecture')
    plt.xticks(rotation=45)
    plt.axhline(y=1.0, color='r', linestyle='--', label='No Improvement (1.0x)')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'model_performance_variation.png'))
    plt.close()
    
    # Line plot comparing model performance across RNG types
    plt.figure(figsize=(14, 8))
    
    # Reshape data for line plot
    line_data = grouped.pivot(index='model_type', columns=['rng_type', 'processed'], values='improvement_factor')
    
    # Plot each model as a line across RNG types
    line_data.plot(marker='o', markersize=8, linewidth=2, figsize=(14, 8))
    
    plt.title('Model Performance Trends Across RNG Types')
    plt.ylabel('Improvement Factor over Random Guessing')
    plt.xlabel('Model Architecture')
    plt.axhline(y=1.0, color='r', linestyle='--', label='No Improvement (1.0x)')
    plt.grid(True, alpha=0.3)
    plt.legend(title='RNG Type', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'model_performance_trends.png'))
    plt.close()
    
    # NEW: Radar chart comparing model architectures across RNG types
    plt.figure(figsize=(12, 10))
    
    # Prepare data for radar chart - use pivot table
    radar_data = pivot_df.copy()
    
    # Get categories (columns) and groups (model types)
    categories = radar_data.columns.tolist()
    groups = radar_data.index.tolist()
    
    # Number of categories (RNG types)
    N = len(categories)
    
    # What will be the angle of each axis in the plot
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Close the loop
    
    # Initialize the plot
    ax = plt.subplot(111, polar=True)
    
    # Draw one axis per variable and add labels
    plt.xticks(angles[:-1], categories, size=8)
    
    # Draw the y-axis labels (0 to max value)
    max_val = radar_data.max().max() * 1.1  # Add 10% margin
    ax.set_ylim(0, max_val)
    
    # Plot each model
    for i, model in enumerate(groups):
        values = radar_data.loc[model].values.tolist()
        values += values[:1]  # Close the loop
        
        # Plot values
        ax.plot(angles, values, linewidth=2, linestyle='solid', label=model)
        ax.fill(angles, values, alpha=0.1)
    
    # Add a legend
    plt.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1))
    plt.title('Model Performance Across RNG Types (Radar Chart)', size=15)
    
    # Adjust layout and save
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'model_performance_radar.png'))
    plt.close()
    
    logger.info(f"Model comparison plots saved to {output_dir}")

def process_dataset_with_models(dataset_info, args, model_types):
    """
    Process a dataset with multiple neural network architectures
    """
    logger.info(f"\n{'='*80}")
    logger.info(f"Processing {dataset_info['name']} ({dataset_info['rng_type']}, {'PP' if dataset_info['processed'] else 'UP'})")
    logger.info(f"{'='*80}")
    
    # Set device for PyTorch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create output directory for this dataset
    output_subdir = f"{dataset_info['rng_type']}{'_PP' if dataset_info['processed'] else '_UP'}"
    dataset_output_dir = os.path.join(args.output_dir, output_subdir)
    os.makedirs(dataset_output_dir, exist_ok=True)
    
    try:
        # Load and preprocess the dataset
        dataset = EnhancedBitStreamDataset(
            dataset_info['path'], 
            span=args.span, 
            max_sequences=args.max_sequences
        )
        
        # Check if dataset was loaded successfully
        if len(dataset) == 0:
            logger.error(f"Could not extract valid sequences from {dataset_info['name']}")
            return None
        
        # Split into train/val/test sets
        val_size = int(args.val_split * len(dataset))
        test_size = int(args.test_split * len(dataset))
        train_size = len(dataset) - val_size - test_size
        
        if train_size <= 0 or val_size <= 0 or test_size <= 0:
            logger.warning(f"Dataset too small to split. Using as training only.")
            train_size = max(len(dataset) - 10, int(len(dataset) * 0.8))
            val_size = min(5, int(len(dataset) * 0.1))
            test_size = len(dataset) - train_size - val_size
        
        train_dataset, val_dataset, test_dataset = random_split(
            dataset, [train_size, val_size, test_size]
        )
        
        logger.info(f"Dataset splits: Train={train_size}, Validation={val_size}, Test={test_size}")
        
        # Create data loaders
        batch_size = min(args.batch_size, train_size // 2) if train_size > 1 else 1
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size) if val_size > 0 else None
        test_loader = DataLoader(test_dataset, batch_size=batch_size) if test_size > 0 else None
        
        # Process with each model type
        all_results = []
        
        for model_type in model_types:
            logger.info(f"\nEvaluating with {model_type} architecture")
            
            # Create model directory
            model_dir = os.path.join(dataset_output_dir, model_type)
            os.makedirs(model_dir, exist_ok=True)
            
            # Create the model
            model = get_model_by_name(
                model_type,
                input_dim=1,
                output_dim=256,  # 8-bit prediction = 256 classes
                hidden_dim=args.hidden_dim,
                num_layers=args.num_layers,
                dropout=args.dropout
            )
            
            # Model name based on dataset and model type
            model_base = os.path.splitext(dataset_info['name'])[0].replace('.', '_')
            model_path = os.path.join(model_dir, f"{model_base}_{model_type}_model")
            
            # Train the model
            logger.info(f"Training {model_type} model...")
            start_time = datetime.now()
            
            training_metrics = train_model(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                epochs=args.epochs,
                lr=args.learning_rate,
                device=device,
                model_path=model_path,
                early_stop_patience=args.early_stop_patience
            )
            
            training_time = (datetime.now() - start_time).total_seconds()
            
            # Generate training plot
            plot_path = os.path.join(model_dir, f"{model_base}_{model_type}_training.png")
            title = f"{model_type.upper()} - {dataset_info['rng_type']} {'(Post-processed)' if dataset_info['processed'] else '(Unprocessed)'}"
            generate_training_plot(training_metrics, title, plot_path)
            
            # Test the model
            logger.info(f"Evaluating {model_type} model on test data...")
            
            # Load the best model if available
            best_model_path = f"{model_path}_best.pt"
            if os.path.exists(best_model_path):
                model.load_state_dict(torch.load(best_model_path, map_location=device))
                logger.info(f"Loaded best model from {best_model_path}")
            
            if test_loader:
                evaluation_metrics = evaluate_model(model, test_loader, device)
                
                # Collect metrics
                result = {
                    'dataset': dataset_info['name'],
                    'rng_type': dataset_info['rng_type'],
                    'processed': 'PP' if dataset_info['processed'] else 'UP',
                    'model_type': model_type,
                    'date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'samples': len(dataset),
                    'train_samples': train_size,
                    'val_samples': val_size,
                    'test_samples': test_size,
                    'training_time': training_time,
                    'epochs': training_metrics['epochs_completed'],
                    'test_loss': evaluation_metrics['test_loss'],
                    'test_accuracy': evaluation_metrics['test_accuracy'],
                    'improvement_factor': evaluation_metrics['improvement_factor'],
                    'random_guess_accuracy': evaluation_metrics['random_guess_accuracy']
                }
                
                all_results.append(result)
                
                # Save metrics to CSV
                metrics_df = pd.DataFrame([result])
                metrics_file = os.path.join(model_dir, f"{model_base}_{model_type}_metrics.csv")
                metrics_df.to_csv(metrics_file, index=False)
            else:
                logger.warning("No test data available for evaluation.")
        
        return all_results
        
    except Exception as e:
        logger.error(f"Error processing {dataset_info['name']}: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def run_sequence_scaling_experiment(dataset_info, args, model_types):
    """
    Run an experiment to evaluate how model performance scales with sequence size
    
    This function runs each model on the same RNG data with increasing sequence sizes
    and tracks performance and computational metrics.
    """
    logger.info(f"\n{'='*80}")
    logger.info(f"Running sequence scaling experiment for {dataset_info['name']} ({dataset_info['rng_type']}, {'PP' if dataset_info['processed'] else 'UP'})")
    logger.info(f"{'='*80}")
    
    # Set device for PyTorch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create output directory for this dataset
    output_subdir = f"{dataset_info['rng_type']}{'_PP' if dataset_info['processed'] else '_UP'}"
    dataset_output_dir = os.path.join(args.output_dir, output_subdir)
    os.makedirs(dataset_output_dir, exist_ok=True)
    
    # Store results for all sequence sizes and models
    scaling_results = []
    
    # For each model type
    for model_type in model_types:
        model_dir = os.path.join(dataset_output_dir, model_type)
        os.makedirs(model_dir, exist_ok=True)
        
        # For each sequence size
        for seq_size in SEQUENCE_SIZES:
            try:
                logger.info(f"\n{'-'*60}")
                logger.info(f"Testing {model_type} with target of {seq_size} bit windows")
                logger.info(f"{'-'*60}")
                
                # Check if results already exist
                if check_existing_results(dataset_info, model_type, seq_size, args.output_dir):
                    continue
                
                # Calculate dynamic span based on sequence size if enabled
                if args.dynamic_span:
                    # Use 80% of training data size for span calculation (train split is 60%)
                    effective_train_size = int(seq_size * 0.6)
                    
                    # Direct square root scaling calculation
                    if effective_train_size <= 1000:
                        # Use base span for small datasets
                        dynamic_span = args.span
                    else:
                        # Square root scaling: directly proportional to sqrt of dataset size
                        dynamic_span = int(math.sqrt(effective_train_size) / math.sqrt(1000) * args.span)
                        
                        # Round to nearest multiple of 8 to maintain byte alignment
                        dynamic_span = round(dynamic_span / 8) * 8
                        
                        # Apply minimum and maximum span constraints
                        dynamic_span = max(args.min_span, dynamic_span)
                        if args.max_span is not None:
                            dynamic_span = min(dynamic_span, args.max_span)
                    
                    logger.info(f"Using dynamic span of {dynamic_span} for target of {seq_size} bit windows (base span: {args.span})")
                    span = dynamic_span
                else:
                    span = args.span
                    logger.info(f"Using fixed span of {span} for target of {seq_size} bit windows")
                
                # Load only the specified number of sequences with the calculated span
                dataset = process_large_dataset(
                    dataset_info, 
                    span=span,  # Use the calculated span
                    seq_size=seq_size  # Target number of bit windows to extract
                )
                
                if len(dataset) == 0:
                    logger.error(f"Could not extract any valid bit windows from {dataset_info['name']}")
                    continue
                    
                total_windows = len(dataset)
                logger.info(f"Loaded bit windows: {total_windows} (requested: {seq_size})")
                
                # REMOVED: Skip if we don't have enough data for this size
                # We'll proceed with whatever windows we could extract from the raw bit stream
                
                # Split into train/val/test sets
                val_size = int(args.val_split * len(dataset))
                test_size = int(args.test_split * len(dataset))
                train_size = len(dataset) - val_size - test_size
                
                train_dataset, val_dataset, test_dataset = random_split(
                    dataset, [train_size, val_size, test_size]
                )
                
                logger.info(f"Dataset splits: Train={train_size}, Validation={val_size}, Test={test_size} bit windows")
                
                # Create data loaders
                batch_size = min(args.batch_size, train_size // 2) if train_size > 1 else 1
                train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
                val_loader = DataLoader(val_dataset, batch_size=batch_size) if val_size > 0 else None
                test_loader = DataLoader(test_dataset, batch_size=batch_size) if test_size > 0 else None
                
                # Create the model
                model = get_model_by_name(
                    model_type,
                    input_dim=1,
                    output_dim=256,  # 8-bit prediction = 256 classes
                    hidden_dim=args.hidden_dim,
                    num_layers=args.num_layers,
                    dropout=args.dropout
                )
                
                # Model paths with sequence size and span in the name
                model_base = os.path.splitext(dataset_info['name'])[0].replace('.', '_')
                model_path = os.path.join(
                    model_dir, 
                    f"{model_base}_{model_type}_{seq_size}_targetwindows_span{span}_model"
                )
                
                # Measure initial memory usage
                initial_memory = get_memory_usage()
                
                # Train the model and time it
                logger.info(f"Training {model_type} model...")
                start_time = time.time()
                start_memory = get_memory_usage()
                
                training_metrics = train_model(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    epochs=args.epochs,
                    lr=args.learning_rate,
                    device=device,
                    model_path=model_path,
                    early_stop_patience=args.early_stop_patience
                )
                
                training_time = time.time() - start_time
                peak_memory = get_memory_usage()
                memory_increase = peak_memory - initial_memory
                
                logger.info(f"Training completed in {format_time(training_time)}")
                logger.info(f"Memory usage: {peak_memory:.2f} MB (increase: {memory_increase:.2f} MB)")
                
                # Generate publication-quality training plot
                plot_path = os.path.join(
                    model_dir, 
                    f"{model_base}_{model_type}_{seq_size}_targetwindows_span{span}_training.pdf"
                )
                
                # Don't include title for publication plots
                generate_training_plot(training_metrics, "", plot_path)
                
                # Test the model
                logger.info(f"Evaluating {model_type} model on test data...")
                
                # Load the best model if available
                best_model_path = f"{model_path}_best.pt"
                if os.path.exists(best_model_path):
                    model.load_state_dict(torch.load(best_model_path, map_location=device))
                    logger.info(f"Loaded best model from {best_model_path}")
                
                # Time the evaluation phase
                eval_start_time = time.time()
                evaluation_metrics = evaluate_model(model, test_loader, device)
                eval_time = time.time() - eval_start_time
                
                # Collect all metrics
                result = {
                    'dataset': dataset_info['name'],
                    'rng_type': dataset_info['rng_type'],
                    'processed': 'PP' if dataset_info['processed'] else 'UP',
                    'model_type': model_type,
                    'target_window_size': seq_size,
                    'actual_windows': total_windows,
                    'span': span,  # Store the span used
                    'date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'train_samples': train_size,
                    'val_samples': val_size,
                    'test_samples': test_size,
                    'training_time': training_time,
                    'evaluation_time': eval_time,
                    'peak_memory_mb': peak_memory,
                    'memory_increase_mb': memory_increase,
                    'epochs': training_metrics['epochs_completed'],
                    'test_loss': evaluation_metrics['test_loss'],
                    'test_accuracy': evaluation_metrics['test_accuracy'],
                    'improvement_factor': evaluation_metrics['improvement_factor'],
                    'random_guess_accuracy': evaluation_metrics['random_guess_accuracy']
                }
                
                scaling_results.append(result)
                
                # Save individual result to CSV
                metrics_df = pd.DataFrame([result])
                metrics_file = os.path.join(
                    model_dir, 
                    f"{model_base}_{model_type}_{seq_size}_targetwindows_span{span}_metrics.csv"
                )
                metrics_df.to_csv(metrics_file, index=False)
                
                # Clean up to free memory
                del model
                del dataset  # Explicitly delete the dataset to free memory
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                
            except Exception as e:
                logger.error(f"Error processing {seq_size} bit windows with {model_type}: {str(e)}")
                import traceback
                traceback.print_exc()
                continue
                
    # Return all results for this dataset
    return scaling_results

def generate_sequence_scaling_plots(results_df, output_dir):
    """Generate publication-quality plots showing how model performance scales with sequence size"""
    os.makedirs(output_dir, exist_ok=True)
    
    # If 'sequence_size' doesn't exist but 'target_window_size' does, create a copy of that column
    if 'sequence_size' not in results_df.columns and 'target_window_size' in results_df.columns:
        results_df['sequence_size'] = results_df['target_window_size']
        logger.info("Using 'target_window_size' as 'sequence_size' for plotting")
    
    # Set publication-quality plot styles
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.figsize': (8, 6),
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1,
    })
    
    # 1. Line plot of improvement factor vs sequence size
    plt.figure(figsize=(9, 6))
    
    # Group by model type and sequence size
    grouped = results_df.groupby(['model_type', 'sequence_size'])['improvement_factor'].mean().reset_index()
    
    # Create pivot table for plotting
    pivot_df = grouped.pivot(
        index='sequence_size',
        columns='model_type',
        values='improvement_factor'
    )
    
    # Define distinctive colors for better visual separation (addressing reviewer color concern)
    distinctive_colors = [
        '#1f77b4',  # Blue
        '#ff7f0e',  # Orange  
        '#2ca02c',  # Green
        '#d62728',  # Red
        '#9467bd',  # Purple
        '#8c564b',  # Brown
        '#e377c2',  # Pink
        '#7f7f7f',  # Gray
        '#bcbd22',  # Olive
        '#17becf',  # Cyan
        '#ff6600',  # Dark Orange
        '#0066cc',  # Dark Blue
        '#cc0066',  # Dark Pink
        '#66cc00',  # Lime Green
        '#6600cc'   # Dark Purple
    ]
    
    # Plot with enhanced colors and markers for better discrimination
    ax = pivot_df.plot(marker='o', markersize=8, linewidth=3, 
                       color=distinctive_colors[:len(pivot_df.columns)])
    plt.xscale('log')
    
    # No title for publication plots
    plt.xlabel('Number of Training Sequences (log scale)')
    plt.ylabel('Improvement Factor over Random Guessing')
    plt.axhline(y=1.0, color='r', linestyle='--', alpha=0.7, label='No Improvement (1.0x)')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.legend(frameon=True, framealpha=0.7)
    
    # Save the figure
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'scaling_improvement_factor.pdf'))
    plt.savefig(os.path.join(output_dir, 'scaling_improvement_factor.png'))
    plt.close()
    
    # 2. Training time vs sequence size
    plt.figure(figsize=(9, 6))
    
    # Group by model type and sequence size for training time
    time_grouped = results_df.groupby(['model_type', 'sequence_size'])['training_time'].mean().reset_index()
    
    # Create pivot table for plotting
    time_pivot_df = time_grouped.pivot(
        index='sequence_size',
        columns='model_type',
        values='training_time'
    )
    
    # Plot with enhanced colors and markers for better discrimination
    ax = time_pivot_df.plot(marker='s', markersize=8, linewidth=3,
                           color=distinctive_colors[:len(time_pivot_df.columns)])
    plt.xscale('log')
    plt.yscale('log')
    
    plt.xlabel('Number of Training Sequences (log scale)')
    plt.ylabel('Training Time (seconds, log scale)')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.legend(frameon=True, framealpha=0.7)
    
    # Save the figure
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'scaling_training_time.pdf'))
    plt.savefig(os.path.join(output_dir, 'scaling_training_time.png'))
    plt.close()
    
    # 3. Memory usage vs sequence size
    plt.figure(figsize=(9, 6))
    
    # Group by model type and sequence size for memory usage
    mem_grouped = results_df.groupby(['model_type', 'sequence_size'])['peak_memory_mb'].mean().reset_index()
    
    # Create pivot table for plotting
    mem_pivot_df = mem_grouped.pivot(
        index='sequence_size',
        columns='model_type',
        values='peak_memory_mb'
    )
    
    # Plot with enhanced colors and distinctive markers for better discrimination
    ax = mem_pivot_df.plot(marker='^', markersize=8, linewidth=3,
                          color=distinctive_colors[:len(mem_pivot_df.columns)])
    plt.xscale('log')
    
    plt.xlabel('Number of Training Sequences (log scale)')
    plt.ylabel('Peak Memory Usage (MB)')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.legend(frameon=True, framealpha=0.7)
    
    # Save the figure
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'scaling_memory_usage.pdf'))
    plt.savefig(os.path.join(output_dir, 'scaling_memory_usage.png'))
    plt.close()
    
    # 4. Efficiency plot (improvement factor per training second)
    plt.figure(figsize=(9, 6))
    
    # Calculate efficiency metric
    results_df['efficiency'] = results_df['improvement_factor'] / results_df['training_time']
    
    # Group by model type and sequence size for efficiency
    eff_grouped = results_df.groupby(['model_type', 'sequence_size'])['efficiency'].mean().reset_index()
    
    # Create pivot table for plotting
    eff_pivot_df = eff_grouped.pivot(
        index='sequence_size',
        columns='model_type',
        values='efficiency'
    )
    
    # Plot with enhanced colors and distinctive markers for better discrimination
    ax = eff_pivot_df.plot(marker='D', markersize=8, linewidth=3,
                          color=distinctive_colors[:len(eff_pivot_df.columns)])
    plt.xscale('log')
    plt.yscale('log')
    
    plt.xlabel('Number of Training Sequences (log scale)')
    plt.ylabel('Efficiency (Improvement Factor per Second, log scale)')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.legend(frameon=True, framealpha=0.7)
    
    # Save the figure
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'scaling_efficiency.pdf'))
    plt.savefig(os.path.join(output_dir, 'scaling_efficiency.png'))
    plt.close()
    
    # 5. Heatmap of improvement factor by model type and sequence size
    plt.figure(figsize=(16, 12))  # Larger figure for enhanced readability
    
    heatmap_data = grouped.pivot(
        index='model_type',
        columns='sequence_size',
        values='improvement_factor'
    )
    
    # Generate heatmap with enhanced fonts
    sns.heatmap(heatmap_data, annot=True, fmt='.2f', cmap='viridis',
                annot_kws={'size': 18, 'weight': 'bold'},  # Large, bold annotations
                cbar_kws={'shrink': 0.8})  # Adjust colorbar size
    plt.xlabel('Number of Training Sequences', fontsize=22, weight='bold')
    plt.ylabel('Model Architecture', fontsize=22, weight='bold')
    
    # Enhance tick labels
    plt.xticks(fontsize=20, weight='bold')
    plt.yticks(fontsize=20, weight='bold', rotation=0)
    
    # Save the figure
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'scaling_heatmap.pdf'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'scaling_heatmap.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 6. RNG type comparison across sequence sizes
    if 'rng_type' in results_df.columns:
        plt.figure(figsize=(10, 7))
        
        # Group by RNG type, processing type, and sequence size
        rng_grouped = results_df.groupby(['rng_type', 'processed', 'sequence_size'])['improvement_factor'].mean().reset_index()
        
        # Create pivot table for plotting
        rng_pivot_df = rng_grouped.pivot(
            index='sequence_size',
            columns=['rng_type', 'processed'],
            values='improvement_factor'
        )
        
        # Define distinctive colors for RNG types (addressing reviewer color similarity concern)
        rng_colors = {
            'QRNG': '#2E8B57',      # Sea Green (for quantum)
            'PRNG': '#B22222',      # Fire Brick (for pseudo-random)
            'CS-PRNG': '#4169E1',   # Royal Blue (for cryptographic)
        }
        
        # Create color list for plot
        plot_colors = []
        for col in rng_pivot_df.columns:
            rng_type = col[0]  # First level of multi-index
            processed = col[1]  # Second level (PP/UP)
            base_color = rng_colors.get(rng_type, '#000000')
            # Make unprocessed (UP) versions darker
            if processed == 'UP':
                # Darken the color for UP data
                if base_color == '#2E8B57':  # QRNG
                    plot_colors.append('#1F5F3F')  # Darker green
                elif base_color == '#B22222':  # PRNG  
                    plot_colors.append('#8B1A1A')  # Darker red
                elif base_color == '#4169E1':  # CS-PRNG
                    plot_colors.append('#2E4BC7')  # Darker blue
                else:
                    plot_colors.append(base_color)
            else:
                plot_colors.append(base_color)
        
        # Plot with enhanced colors and distinctive markers
        ax = rng_pivot_df.plot(marker='o', markersize=8, linewidth=3, 
                               color=plot_colors)
        plt.xscale('log')
        
        plt.xlabel('Number of Training Sequences (log scale)')
        plt.ylabel('Improvement Factor over Random Guessing')
        plt.axhline(y=1.0, color='r', linestyle='--', alpha=0.7, label='No Improvement (1.0x)')
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.legend(title='RNG Type', frameon=True, framealpha=0.7)
        
        # Save the figure
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'scaling_by_rng_type.pdf'))
        plt.savefig(os.path.join(output_dir, 'scaling_by_rng_type.png'))
        plt.close()
    
    logger.info(f"Sequence scaling plots saved to {output_dir}")

def process_large_dataset(dataset_info, span, seq_size):
    """
    Process large datasets in chunks to avoid memory issues
    Returns a dataset with the requested number of sequences
    
    Args:
        dataset_info (dict): Dictionary containing dataset information
        span (int): The span (input sequence length) to use
        seq_size (int): The number of sequences to process
    
    Returns:
        Dataset: A PyTorch Dataset object containing the processed sequences
    """
    logger.info(f"Processing large dataset in chunks (target: {seq_size} sequences, span: {span})")
    
    # For very large sequence sizes, process the data in smaller chunks
    # Reduce chunk size for million+ sequence processing to avoid memory issues
    if seq_size >= 1000000:
        chunk_size = 5000  # Smaller chunks for very large datasets
    elif seq_size >= 100000:
        chunk_size = 8000  # Medium chunks for large datasets
    else:
        chunk_size = 10000  # Original size for smaller datasets
        
    num_chunks = math.ceil(seq_size / chunk_size)
    
    all_inputs = []
    all_targets = []
    total_processed = 0
    
    file_path = dataset_info['path']
    file_ext = os.path.splitext(file_path)[1].lower()
    seq_length = (span+1) * 8  # Note: Using the provided span parameter
    
    try:
        # For binary files, read in chunks
        if file_ext == '.dat':
            with open(file_path, 'rb') as f:
                for chunk_idx in range(num_chunks):
                    if total_processed >= seq_size:
                        break
                    
                    # Calculate how many bytes to read in this chunk
                    # We need seq_length bits per sequence, so seq_length/8 bytes per sequence
                    bytes_per_sequence = math.ceil(seq_length / 8)
                    bytes_to_read = bytes_per_sequence * chunk_size
                    
                    binary_chunk = f.read(bytes_to_read)
                    if not binary_chunk:
                        break
                    
                    # Convert binary data to a string of 0s and 1s
                    bit_chunk = ''.join([format(b, '08b') for b in binary_chunk])
                    
                    # Create sequences from this chunk
                    inputs, targets = create_sequences(bit_chunk, span, min(chunk_size, seq_size - total_processed))
                    
                    if inputs is not None and len(inputs) > 0:
                        all_inputs.append(inputs)
                        all_targets.append(targets)
                        total_processed += len(inputs)
                        logger.info(f"Processed {total_processed}/{seq_size} sequences")
                        
                    # Force garbage collection after each chunk for large sequence sizes
                    if seq_size >= 100000:
                        import gc
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        
                    # For extremely large datasets, save intermediates to disk and clear memory
                    if seq_size >= 1000000 and len(all_inputs) > 10:
                        # Combine accumulated chunks
                        combined_inputs = np.vstack(all_inputs)
                        combined_targets = np.concatenate(all_targets)
                        
                        # Clear the lists to free memory
                        all_inputs = [combined_inputs]
                        all_targets = [combined_targets]
                        
                        # Force garbage collection
                        import gc
                        gc.collect()
        
        # For text files, read line by line
        else:
            with open(file_path, 'r') as f:
                bit_buffer = ""
                for line in f:
                    if total_processed >= seq_size:
                        break
                    
                    # Extract bits from this line
                    for char in line:
                        if char == '0':
                            bit_buffer += '0'
                        elif char == '1':
                            bit_buffer += '1'
                    
                    # Process when we have enough bits for at least chunk_size sequences
                    if len(bit_buffer) >= seq_length * chunk_size:
                        # Create sequences from this chunk
                        inputs, targets = create_sequences(bit_buffer, span, min(chunk_size, seq_size - total_processed))
                        
                        if inputs is not None and len(inputs) > 0:
                            all_inputs.append(inputs)
                            all_targets.append(targets)
                            total_processed += len(inputs)
                            logger.info(f"Processed {total_processed}/{seq_size} sequences")
                        
                        # Keep any remaining bits for the next chunk
                        bit_buffer = bit_buffer[seq_length * chunk_size:]
                        
                        # Force garbage collection after each chunk for large sequence sizes
                        if seq_size >= 100000:
                            import gc
                            gc.collect()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            
                        # For extremely large datasets, save intermediates and clear memory
                        if seq_size >= 1000000 and len(all_inputs) > 10:
                            # Combine accumulated chunks
                            combined_inputs = np.vstack(all_inputs)
                            combined_targets = np.concatenate(all_targets)
                            
                            # Clear the lists to free memory
                            all_inputs = [combined_inputs]
                            all_targets = [combined_targets]
                            
                            # Force garbage collection
                            import gc
                            gc.collect()
                
                # Process any remaining bits
                if bit_buffer and total_processed < seq_size:
                    inputs, targets = create_sequences(bit_buffer, span, seq_size - total_processed)
                    if inputs is not None and len(inputs) > 0:
                        all_inputs.append(inputs)
                        all_targets.append(targets)
                        total_processed += len(inputs)
                        logger.info(f"Final batch: processed {len(inputs)} sequences, total {total_processed}")
        
        # Combine all chunks
        if all_inputs and all_targets:
            # For very large datasets, process in smaller batches to reduce memory pressure
            if seq_size >= 1000000:
                logger.info("Creating dataset for very large sequence count - this may take a moment...")
                # If we have multiple arrays, combine them carefully
                if len(all_inputs) > 1:
                    try:
                        # Try vstack, but if memory issues occur, we'll process more carefully
                        combined_inputs = np.vstack(all_inputs)
                        combined_targets = np.concatenate(all_targets)
                    except (MemoryError, RuntimeError):
                        logger.warning("Memory pressure detected. Using incremental approach...")
                        # Process incrementally to avoid memory issues
                        return LargeDatasetWrapper(all_inputs, all_targets)
                else:
                    # Already a single array
                    combined_inputs = all_inputs[0]
                    combined_targets = all_targets[0]
                
                # Create a custom dataset that will handle memory more efficiently
                dataset = CustomBitStreamDataset(combined_inputs, combined_targets)
                logger.info(f"Created dataset with {len(dataset)} sequences using span={span}")
                return dataset
            else:
                # For smaller datasets, standard approach
                combined_inputs = np.vstack(all_inputs)
                combined_targets = np.concatenate(all_targets)
                dataset = CustomBitStreamDataset(combined_inputs, combined_targets)
                logger.info(f"Created dataset with {len(dataset)} sequences using span={span}")
                return dataset
        else:
            logger.error(f"Failed to process any sequences from {dataset_info['name']}")
            return None
            
    except Exception as e:
        logger.error(f"Error processing large dataset {dataset_info['name']}: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

# Add a new class to handle extremely large datasets
class LargeDatasetWrapper(Dataset):
    """Dataset wrapper that handles very large datasets by processing chunks on-the-fly"""
    def __init__(self, input_chunks, target_chunks):
        self.input_chunks = input_chunks
        self.target_chunks = target_chunks
        
        # Calculate total length
        self.total_length = sum(chunk.shape[0] for chunk in self.input_chunks)
        
        # Create index mapping for efficient __getitem__
        self.chunk_indices = []
        current_idx = 0
        for i, chunk in enumerate(self.input_chunks):
            chunk_size = chunk.shape[0]
            self.chunk_indices.extend([(i, j) for j in range(chunk_size)])
            current_idx += chunk_size
    
    def __len__(self):
        return self.total_length
    
    def __getitem__(self, idx):
        # Find which chunk contains the requested index
        chunk_idx, inner_idx = self.chunk_indices[idx]
        
        # Get the data
        x = torch.FloatTensor(self.input_chunks[chunk_idx][inner_idx])
        y = self.target_chunks[chunk_idx][inner_idx]
        
        return x, y

def create_sequences(bit_stream, span, max_sequences):
    """
    Create input/output sequences from a bit stream
    Returns normalized inputs and target values
    """
    seq_length = (span+1) * 8
    
    # Check if we have enough bits
    if len(bit_stream) < seq_length:
        return None, None
    
    # Limit the number of sequences to create
    max_idx = min(len(bit_stream) - seq_length + 1, max_sequences)
    
    input_seqs = []
    target_vals = []
    
    # Create sliding windows of bit sequences
    for i in range(int(max_idx)):
        seq = bit_stream[i:i+seq_length]
        
        input_seq = seq[:span*8]
        target_seq = seq[span*8:]  # Fixed: using span parameter instead of self.span
        
        # Process input sequence - convert to integers
        try:
            bits = np.array([int(b) for b in input_seq], dtype=int)
            reshaped = bits.reshape(span, 8)
            integers = []
            
            for group in reshaped:
                binary_str = ''.join(map(str, group))
                integers.append(int(binary_str, 2))
            
            input_seqs.append(integers)
            
            # Process target bits - convert to integer (0-255)
            target_int = int(target_seq, 2)
            target_vals.append(target_int)
        except Exception as e:
            # Skip sequences with parsing errors
            continue
    
    # Check if we created any valid sequences
    if not input_seqs:
        return None, None
    
    # Convert to numpy arrays
    input_seqs = np.array(input_seqs, dtype=float) / 256.0  # Normalize by dividing by 256
    target_vals = np.array(target_vals, dtype=int)
    
    return input_seqs, target_vals

class CustomBitStreamDataset(Dataset):
    """Custom dataset created from pre-processed sequences"""
    def __init__(self, input_seqs, target_vals):
        """
        Args:
            input_seqs (np.ndarray): Array of input sequences
            target_vals (np.ndarray): Array of target values
        """
        self.input_seqs = input_seqs
        self.target_vals = target_vals
    
    def __len__(self):
        return len(self.input_seqs)
    
    def __getitem__(self, idx):
        x = torch.FloatTensor(self.input_seqs[idx])
        y = self.target_vals[idx]
        return x, y

def check_existing_results(dataset_info, model_type, seq_size, output_dir, force_reprocess=False):
    """
    Check if results already exist for the given dataset, model, and sequence size
    Returns True if results exist, False otherwise
    
    Args:
        dataset_info (dict): Information about the dataset
        model_type (str): The neural network model type
        seq_size (int): The sequence size to check
        output_dir (str): Output directory path
        force_reprocess (bool): If True, always return False to force reprocessing
    """
    # If force_reprocess is enabled, always return False to reprocess
    if force_reprocess:
        return False
        
    output_subdir = f"{dataset_info['rng_type']}{'_PP' if dataset_info['processed'] else '_UP'}"
    model_dir = os.path.join(output_dir, output_subdir, model_type)
    
    # Skip if directory doesn't exist yet
    if not os.path.exists(model_dir):
        return False
    
    # Get the base name of the dataset file
    model_base = os.path.splitext(dataset_info['name'])[0].replace('.', '_')
    
    # Check for metrics files with appropriate dataset name and sequence size
    if os.path.exists(model_dir):
        # Look for files that match both the dataset name AND the sequence size
        for filename in os.listdir(model_dir):
            if (filename.startswith(f"{model_base}_{model_type}") and  # Must match this specific dataset
                (f"_{seq_size}_targetwindows_" in filename or 
                 f"_{seq_size}_sequences_" in filename or
                 f"_{seq_size}_" in filename)) and filename.endswith("_metrics.csv"):
                
                # Found a matching file, check if it has content
                metrics_file = os.path.join(model_dir, filename)
                try:
                    if os.path.getsize(metrics_file) > 0:
                        logger.info(f"Found existing results for {dataset_info['name']} with {model_type} at {seq_size} bit windows. Skipping.")
                        return True
                except:
                    pass
    
    # No matching results found for this specific dataset, need to process it
    logger.info(f"No existing results found for {dataset_info['name']} with {model_type} at {seq_size} bit windows. Will process.")
    return False

def main():
    """Main function for sequence scaling experiments"""
    parser = argparse.ArgumentParser(description="Evaluate how RNG predictability scales with sequence size")
    
    # Dataset arguments
    parser.add_argument('--qrng-only', action='store_true', 
                        help='Process only QRNG datasets')
    parser.add_argument('--prng-only', action='store_true',
                        help='Process only PRNG datasets')
    parser.add_argument('--cs-prng-only', action='store_true',
                        help='Process only CS-PRNG datasets')
    parser.add_argument('--processed', action='store_true',
                        help='Use post-processed datasets (PP)')
    parser.add_argument('--unprocessed', action='store_true',
                        help='Use unprocessed datasets (UP)')
    
    # New argument to force reprocessing of all files
    parser.add_argument('--force-reprocess', action='store_true',
                        help='Force reprocessing of files even if results already exist')
    
    # Model parameters
    parser.add_argument('--span', type=int, default=24,
                        help='Number of 8-bit sequences to use as input')
    parser.add_argument('--dynamic-span', action='store_true', default=True,
                        help='Enable dynamic span based on sequence size (enabled by default)')
    parser.add_argument('--fixed-span', action='store_true',
                        help='Disable dynamic span and use fixed span size')
    parser.add_argument('--min-span', type=int, default=24,
                        help='Minimum span value when using dynamic span')
    parser.add_argument('--max-span', type=int, default=96,
                        help='Maximum span value when using dynamic span')
    parser.add_argument('--hidden-dim', type=int, default=256,
                        help='Hidden dimension for models')
    parser.add_argument('--num-layers', type=int, default=2,
                        help='Number of layers in the models')
    parser.add_argument('--dropout', type=float, default=0.2,
                        help='Dropout rate')
    parser.add_argument('--models', type=str, nargs='+', 
                        # Include all available models by default
                        default=['lstm', 'bilstm', 'gru', 'conv1d', 'dilated_conv', 'resnet', 
                                 'cnn_lstm', 'attention_rnn', 'tcn', 'cnn_transformer', 'memory_rnn',
                                 'transformer', 'enhanced_transformer', 'binary_pattern_cnn', 'hybrid_rng_predictor'],
                        help='Model architectures to evaluate')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=100,
                        help='Maximum number of training epochs')
    parser.add_argument('--batch-size', type=int, default=128,
                        help='Training batch size')
    parser.add_argument('--learning-rate', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--val-split', type=float, default=0.2,
                        help='Validation split ratio')
    parser.add_argument('--test-split', type=float, default=0.2,
                        help='Test split ratio')
    parser.add_argument('--early-stop-patience', type=int, default=10,
                        help='Early stopping patience')
    
    # Output parameters
    parser.add_argument('--output-dir', type=str, default=RESULTS_DIR,
                        help='Directory to save results')
    
    # Sequence size testing parameters (defaults to no override, will use SEQUENCE_SIZES)
    parser.add_argument('--sequence-sizes', type=int, nargs='+',
                        help='Override default sequence sizes to test')
    parser.add_argument('--max-sequences', type=int, default=None,
                        help='Maximum number of sequences to process per file')
    
    args = parser.parse_args()
    
    # Process dynamic span flag and fixed-span override
    if args.fixed_span:
        args.dynamic_span = False
        logger.info("Using fixed span mode (dynamic span disabled)")
    else:
        logger.info(f"Using dynamic span mode with base span={args.span}, min={args.min_span}, max={args.max_span}")
    
    # Override sequence sizes if specified
    global SEQUENCE_SIZES
    if args.sequence_sizes:
        SEQUENCE_SIZES = args.sequence_sizes
        
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    logger.info(f"Results will be saved to: {args.output_dir}")
    
    # Validate model types
    available_models = [
        'lstm', 'bilstm', 'gru', 'conv1d', 'dilated_conv', 'resnet',
        'cnn_lstm', 'attention_rnn', 'tcn', 'cnn_transformer', 'memory_rnn',
        'transformer', 'enhanced_transformer', 'binary_pattern_cnn', 'hybrid_rng_predictor'
    ]
    
    for model in args.models:
        if model not in available_models:
            logger.error(f"Unknown model type: {model}")
            logger.info(f"Available models: {', '.join(available_models)}")
            return
    
    logger.info(f"Using model architectures: {', '.join(args.models)}")
    logger.info(f"Testing sequence sizes: {SEQUENCE_SIZES}")
    
    # Find datasets based on user selection
    processed = None
    if args.processed:
        processed = True
        logger.info("Using post-processed datasets only")
    elif args.unprocessed:
        processed = False
        logger.info("Using unprocessed datasets only")
    else:
        logger.info("Using both processed and unprocessed datasets")
    
    dataset_files = []
    
    # Find the requested dataset types
    if args.qrng_only:
        qrng_files = find_rng_files(DATA_DIR, "QRNG", processed)
        dataset_files.extend(qrng_files)
        logger.info(f"Found {len(qrng_files)} QRNG datasets")
    elif args.prng_only:
        prng_files = find_rng_files(DATA_DIR, "PRNG", processed)
        dataset_files.extend(prng_files)
        logger.info(f"Found {len(prng_files)} PRNG datasets")
    elif args.cs_prng_only:
        cs_prng_files = find_rng_files(DATA_DIR, "CS-PRNG", processed)
        dataset_files.extend(cs_prng_files)
        logger.info(f"Found {len(cs_prng_files)} CS-PRNG datasets")
    else:
        # If no specific type is requested, process all types
        qrng_files = find_rng_files(DATA_DIR, "QRNG", processed)
        prng_files = find_rng_files(DATA_DIR, "PRNG", processed)
        cs_prng_files = find_rng_files(DATA_DIR, "CS-PRNG", processed)
        
        dataset_files.extend(qrng_files)
        dataset_files.extend(prng_files)
        dataset_files.extend(cs_prng_files)
        
        logger.info(f"Found {len(qrng_files)} QRNG, {len(prng_files)} PRNG, and {len(cs_prng_files)} CS-PRNG datasets")
    
    if not dataset_files:
        logger.error("No datasets found. Please check the paths.")
        return
    
    logger.info(f"Total datasets to process: {len(dataset_files)}")
    
    # First, load any existing results
    combined_csv = os.path.join(args.output_dir, "sequence_scaling_results.csv")
    all_scaling_results = []
    
    if os.path.exists(combined_csv):
        try:
            existing_df = pd.read_csv(combined_csv)
            # Convert DataFrame rows to dictionaries and add to our results list
            for _, row in existing_df.iterrows():
                all_scaling_results.append(row.to_dict())
            logger.info(f"Loaded {len(all_scaling_results)} existing results from {combined_csv}")
        except Exception as e:
            logger.warning(f"Error loading existing results: {str(e)}")
    
    # Run sequence scaling experiments on each dataset
    for dataset_info in dataset_files:
        # Run the scaling experiment for this dataset
        scaling_results = run_sequence_scaling_experiment(dataset_info, args, args.models)
        
        if scaling_results:
            # Add new results to our collection
            all_scaling_results.extend(scaling_results)
            
            # Save incremental results after each dataset to avoid losing data
            scaling_df = pd.DataFrame(all_scaling_results)
            scaling_df.to_csv(combined_csv, index=False)
            logger.info(f"Updated combined results in {combined_csv} with {len(scaling_results)} new entries")
    
    # Generate scaling plots and summary tables from the full results collection
    if all_scaling_results:
        # Convert to DataFrame for final processing
        scaling_df = pd.DataFrame(all_scaling_results)
        
        # Save the final combined results
        scaling_df.to_csv(combined_csv, index=False)
        logger.info(f"Final combined sequence scaling results saved to {combined_csv}")
        
        # Generate publication-quality plots for the journal article
        journal_plots_dir = os.path.join(args.output_dir, "journal_plots")
        os.makedirs(journal_plots_dir, exist_ok=True)
        generate_sequence_scaling_plots(scaling_df, journal_plots_dir)
        logger.info(f"Generated publication-quality plots in {journal_plots_dir}")
        
        # Generate summaries by sequence size
        size_summary = scaling_df.groupby(['sequence_size']).agg({
            'training_time': ['mean', 'min', 'max'],
            'peak_memory_mb': ['mean', 'min', 'max'],
            'improvement_factor': ['mean', 'min', 'max']
        }).round(2)
        
        # Fix the multi-level column format
        size_summary.columns = ['_'.join(col).strip() for col in size_summary.columns.values]
        
        size_summary_file = os.path.join(args.output_dir, "summary_by_sequence_size.csv")
        size_summary.to_csv(size_summary_file)
        logger.info(f"Summary by sequence size saved to {size_summary_file}")
        logger.info("\nSummary by sequence size:")
        logger.info(size_summary)
        
        # Summary by model type and sequence size
        model_size_summary = scaling_df.groupby(['model_type', 'sequence_size']).agg({
            'training_time': ['mean'],
            'improvement_factor': ['mean', 'std'],
            'efficiency': ['mean']  # This was calculated in generate_sequence_scaling_plots
        }).round(3)
        
        # Fix the multi-level column format
        model_size_summary.columns = ['_'.join(col).strip() for col in model_size_summary.columns.values]
        
        model_size_file = os.path.join(args.output_dir, "summary_by_model_and_size.csv")
        model_size_summary.to_csv(model_size_file)
        logger.info(f"Summary by model type and sequence size saved to {model_size_file}")
        
        # Find optimal sequence size per model (highest efficiency)
        if 'efficiency' in scaling_df.columns:
            optimal_sizes = scaling_df.loc[scaling_df.groupby('model_type')['efficiency'].idxmax()]
            
            logger.info("\n=== OPTIMAL SEQUENCE SIZE BY MODEL (Best efficiency) ===")
            for _, row in optimal_sizes.iterrows():
                logger.info(f"{row['model_type']}: {row['sequence_size']} sequences " +
                          f"(Improvement: {row['improvement_factor']:.2f}x, Time: {format_time(row['training_time'])})")
        
        logger.info(f"\nSequence scaling evaluation complete. Check results in {args.output_dir}")
        
    else:
        logger.warning("No valid results were generated.")

if __name__ == "__main__":
    main()