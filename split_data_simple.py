"""
Simple data splitting script using only pandas
Creates train, validation, and test splits from boston.csv
"""

import pandas as pd
import numpy as np
import os

def split_data():
    """Split Boston dataset into train, validation, and test sets"""
    
    # Paths
    data_path = 'regression/regretion data_set/boston.csv'
    output_dir = 'regression/regretion data_set/splits'
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    print("="*80)
    print("SPLITTING BOSTON HOUSING DATASET")
    print("="*80)
    
    # Load data
    if not os.path.exists(data_path):
        print(f"\n⚠ ERROR: Dataset not found at: {data_path}")
        return
    
    print(f"\n📂 Loading dataset from: {data_path}")
    df = pd.read_csv(data_path)
    print(f"✓ Loaded: {df.shape[0]} samples, {df.shape[1]} features")
    
    # Check for target variable
    target_col = 'MEDV'
    if target_col not in df.columns:
        print(f"\n⚠ WARNING: '{target_col}' column not found!")
        print("Available columns:", list(df.columns))
        return
    
    print(f"\n📊 Dataset Information:")
    print(f"  Total samples: {df.shape[0]}")
    print(f"  Total features: {df.shape[1]}")
    print(f"  Target variable: {target_col}")
    print(f"  {target_col} range: ${df[target_col].min():,.2f} - ${df[target_col].max():,.2f}")
    print(f"  {target_col} mean: ${df[target_col].mean():,.2f}")
    
    # Shuffle the data
    df_shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Calculate split sizes
    total = len(df_shuffled)
    train_size = int(total * 0.64)  # 64%
    val_size = int(total * 0.16)   # 16%
    # test_size = total - train_size - val_size  # 20%
    
    # Split the data
    train_df = df_shuffled.iloc[:train_size].copy()
    val_df = df_shuffled.iloc[train_size:train_size+val_size].copy()
    test_df = df_shuffled.iloc[train_size+val_size:].copy()
    
    print("\n" + "="*80)
    print("SPLIT SUMMARY")
    print("="*80)
    print(f"\nTraining Set:")
    print(f"  Samples: {len(train_df):,} ({len(train_df)/total*100:.1f}%)")
    print(f"  {target_col} range: ${train_df[target_col].min():,.2f} - ${train_df[target_col].max():,.2f}")
    
    print(f"\nValidation Set:")
    print(f"  Samples: {len(val_df):,} ({len(val_df)/total*100:.1f}%)")
    print(f"  {target_col} range: ${val_df[target_col].min():,.2f} - ${val_df[target_col].max():,.2f}")
    
    print(f"\nTest Set:")
    print(f"  Samples: {len(test_df):,} ({len(test_df)/total*100:.1f}%)")
    print(f"  {target_col} range: ${test_df[target_col].min():,.2f} - ${test_df[target_col].max():,.2f}")
    
    # Save the splits
    print("\n" + "="*80)
    print("SAVING DATA SPLITS")
    print("="*80)
    
    train_file = os.path.join(output_dir, 'train_split.csv')
    val_file = os.path.join(output_dir, 'validation_split.csv')
    test_file = os.path.join(output_dir, 'test_split.csv')
    
    train_df.to_csv(train_file, index=False)
    print(f"✓ Saved: {train_file}")
    
    val_df.to_csv(val_file, index=False)
    print(f"✓ Saved: {val_file}")
    
    test_df.to_csv(test_file, index=False)
    print(f"✓ Saved: {test_file}")
    
    # Create summary
    summary_file = os.path.join(output_dir, 'split_summary.txt')
    with open(summary_file, 'w') as f:
        f.write("BOSTON HOUSING DATASET - DATA SPLIT SUMMARY\n")
        f.write("="*80 + "\n\n")
        f.write(f"Original Dataset: {total} samples, {df.shape[1]} features\n\n")
        f.write("SPLITS:\n")
        f.write(f"  Training:   {len(train_df):,} samples ({len(train_df)/total*100:.1f}%)\n")
        f.write(f"  Validation: {len(val_df):,} samples ({len(val_df)/total*100:.1f}%)\n")
        f.write(f"  Test:       {len(test_df):,} samples ({len(test_df)/total*100:.1f}%)\n\n")
        f.write("TARGET VARIABLE (MEDV) STATISTICS:\n")
        f.write(f"  Training Set:\n")
        f.write(f"    Mean: ${train_df[target_col].mean():,.2f}\n")
        f.write(f"    Std:  ${train_df[target_col].std():,.2f}\n")
        f.write(f"    Min:  ${train_df[target_col].min():,.2f}\n")
        f.write(f"    Max:  ${train_df[target_col].max():,.2f}\n\n")
        f.write(f"  Validation Set:\n")
        f.write(f"    Mean: ${val_df[target_col].mean():,.2f}\n")
        f.write(f"    Std:  ${val_df[target_col].std():,.2f}\n")
        f.write(f"    Min:  ${val_df[target_col].min():,.2f}\n")
        f.write(f"    Max:  ${val_df[target_col].max():,.2f}\n\n")
        f.write(f"  Test Set:\n")
        f.write(f"    Mean: ${test_df[target_col].mean():,.2f}\n")
        f.write(f"    Std:  ${test_df[target_col].std():,.2f}\n")
        f.write(f"    Min:  ${test_df[target_col].min():,.2f}\n")
        f.write(f"    Max:  ${test_df[target_col].max():,.2f}\n")
    
    print(f"✓ Saved: {summary_file}")
    
    print("\n" + "="*80)
    print("✅ DATA SPLITTING COMPLETE!")
    print("="*80)
    print(f"\n📁 Split files saved in: {output_dir}/")
    print("\nFiles created:")
    print(f"  - train_split.csv ({len(train_df)} samples)")
    print(f"  - validation_split.csv ({len(val_df)} samples)")
    print(f"  - test_split.csv ({len(test_df)} samples)")
    print(f"  - split_summary.txt")
    
    return train_df, val_df, test_df

if __name__ == "__main__":
    split_data()

