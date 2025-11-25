"""
Data Preparation Script for House Price Prediction
This script prepares and splits the dataset into train, validation, and test sets
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os

def prepare_data_splits():
    """
    Load the training dataset and split it into train, validation, and test sets
    """
    print("="*80)
    print("DATA PREPARATION AND SPLITTING")
    print("="*80)
    
    # Paths
    data_path = 'regretion data_set/boston.csv'
    output_dir = 'regretion data_set/splits'
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Check if data exists
    if not os.path.exists(data_path):
        print(f"\n⚠ ERROR: Dataset not found at: {data_path}")
        print(f"Please ensure boston.csv is in the 'regretion data_set/' folder")
        return
    
    # Load data
    print(f"\n📂 Loading dataset from: {data_path}")
    df = pd.read_csv(data_path)
    print(f"✓ Loaded: {df.shape[0]} samples, {df.shape[1]} features")
    
    # Check for target variable (MEDV for Boston dataset)
    target_col = 'MEDV'
    if target_col not in df.columns:
        print(f"\n⚠ WARNING: '{target_col}' column not found in dataset!")
        print("Available columns:", list(df.columns))
        print("\nPlease check your dataset.")
        return
    
    # Display basic info
    print(f"\n📊 Dataset Information:")
    print(f"  Total samples: {df.shape[0]}")
    print(f"  Total features: {df.shape[1]}")
    print(f"  Target variable: {target_col}")
    print(f"  {target_col} range: ${df[target_col].min():,.2f} - ${df[target_col].max():,.2f}")
    print(f"  {target_col} mean: ${df[target_col].mean():,.2f}")
    
    # Split the data
    print("\n" + "="*80)
    print("SPLITTING DATA")
    print("="*80)
    
    # Separate features and target
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # First split: 80% train+val, 20% test
    print("\nStep 1: Splitting into Train+Val (80%) and Test (20%)")
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, 
        test_size=0.2, 
        random_state=42,
        shuffle=True
    )
    
    # Second split: 80% train, 20% validation (of the 80% above)
    # This gives us: 64% train, 16% validation, 20% test
    print("Step 2: Splitting Train+Val into Train (80%) and Validation (20%)")
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=0.2,
        random_state=42,
        shuffle=True
    )
    
    # Create DataFrames with target for easier handling
    train_data = X_train.copy()
    train_data['SalePrice'] = y_train
    
    val_data = X_val.copy()
    val_data['SalePrice'] = y_val
    
    test_data = X_test.copy()
    test_data['SalePrice'] = y_test
    
    # Display split information
    print("\n" + "="*80)
    print("SPLIT SUMMARY")
    print("="*80)
    print(f"\nTraining Set:")
    print(f"  Samples: {len(train_data):,} ({len(train_data)/len(df)*100:.1f}%)")
    print(f"  Features: {train_data.shape[1] - 1} (excluding target)")
    print(f"  {target_col} range: ${train_data[target_col].min():,.2f} - ${train_data[target_col].max():,.2f}")
    
    print(f"\nValidation Set:")
    print(f"  Samples: {len(val_data):,} ({len(val_data)/len(df)*100:.1f}%)")
    print(f"  Features: {val_data.shape[1] - 1} (excluding target)")
    print(f"  {target_col} range: ${val_data[target_col].min():,.2f} - ${val_data[target_col].max():,.2f}")
    
    print(f"\nTest Set:")
    print(f"  Samples: {len(test_data):,} ({len(test_data)/len(df)*100:.1f}%)")
    print(f"  Features: {test_data.shape[1] - 1} (excluding target)")
    print(f"  {target_col} range: ${test_data[target_col].min():,.2f} - ${test_data[target_col].max():,.2f}")
    
    # Save the splits
    print("\n" + "="*80)
    print("SAVING DATA SPLITS")
    print("="*80)
    
    train_file = os.path.join(output_dir, 'train_split.csv')
    val_file = os.path.join(output_dir, 'validation_split.csv')
    test_file = os.path.join(output_dir, 'test_split.csv')
    
    train_data.to_csv(train_file, index=False)
    print(f"✓ Saved: {train_file}")
    
    val_data.to_csv(val_file, index=False)
    print(f"✓ Saved: {val_file}")
    
    test_data.to_csv(test_file, index=False)
    print(f"✓ Saved: {test_file}")
    
    # Save split indices for reproducibility
    indices_file = os.path.join(output_dir, 'split_indices.txt')
    with open(indices_file, 'w') as f:
        f.write("DATA SPLIT INDICES\n")
        f.write("="*80 + "\n\n")
        f.write(f"Random State: 42\n")
        f.write(f"Total Samples: {len(df)}\n\n")
        f.write(f"Training Set: {len(train_data)} samples ({len(train_data)/len(df)*100:.1f}%)\n")
        f.write(f"Validation Set: {len(val_data)} samples ({len(val_data)/len(df)*100:.1f}%)\n")
        f.write(f"Test Set: {len(test_data)} samples ({len(test_data)/len(df)*100:.1f}%)\n")
    
    print(f"✓ Saved: {indices_file}")
    
    # Create a summary report
    summary_file = os.path.join(output_dir, 'split_summary.txt')
    with open(summary_file, 'w') as f:
        f.write("DATA SPLIT SUMMARY\n")
        f.write("="*80 + "\n\n")
        f.write(f"Original Dataset: {df.shape[0]} samples, {df.shape[1]} features\n\n")
        f.write("SPLITS:\n")
        f.write(f"  Training:   {len(train_data):,} samples ({len(train_data)/len(df)*100:.1f}%)\n")
        f.write(f"  Validation: {len(val_data):,} samples ({len(val_data)/len(df)*100:.1f}%)\n")
        f.write(f"  Test:       {len(test_data):,} samples ({len(test_data)/len(df)*100:.1f}%)\n\n")
        f.write("TARGET VARIABLE STATISTICS:\n")
        f.write(f"  Training Set:\n")
        f.write(f"    Mean: ${train_data[target_col].mean():,.2f}\n")
        f.write(f"    Std:  ${train_data[target_col].std():,.2f}\n")
        f.write(f"    Min:  ${train_data[target_col].min():,.2f}\n")
        f.write(f"    Max:  ${train_data[target_col].max():,.2f}\n\n")
        f.write(f"  Validation Set:\n")
        f.write(f"    Mean: ${val_data[target_col].mean():,.2f}\n")
        f.write(f"    Std:  ${val_data[target_col].std():,.2f}\n")
        f.write(f"    Min:  ${val_data[target_col].min():,.2f}\n")
        f.write(f"    Max:  ${val_data[target_col].max():,.2f}\n\n")
        f.write(f"  Test Set:\n")
        f.write(f"    Mean: ${test_data[target_col].mean():,.2f}\n")
        f.write(f"    Std:  ${test_data[target_col].std():,.2f}\n")
        f.write(f"    Min:  ${test_data[target_col].min():,.2f}\n")
        f.write(f"    Max:  ${test_data[target_col].max():,.2f}\n")
    
    print(f"✓ Saved: {summary_file}")
    
    print("\n" + "="*80)
    print("✅ DATA PREPARATION COMPLETE!")
    print("="*80)
    print(f"\nAll splits saved in: {output_dir}/")
    print("\nNext steps:")
    print("1. Review the split summary files")
    print("2. Run the main training script: python house_price_prediction.py")
    print("3. The training script will use these splits automatically")
    
    return train_data, val_data, test_data

if __name__ == "__main__":
    prepare_data_splits()

