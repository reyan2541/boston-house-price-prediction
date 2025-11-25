"""
Quick script to inspect the dataset structure
Run this before training to understand the data format
"""

import pandas as pd
import os

def inspect_dataset():
    """Inspect the dataset structure"""
    train_path = 'regretion data_set/train.csv'
    test_path = 'regretion data_set/test.csv'
    
    print("="*80)
    print("DATASET INSPECTION")
    print("="*80)
    
    if not os.path.exists(train_path):
        print(f"\n⚠ File not found: {train_path}")
        print("Please download the dataset from Kaggle and place it in 'regretion data_set/' folder")
        return
    
    # Load training data
    print(f"\nLoading: {train_path}")
    df = pd.read_csv(train_path)
    
    print(f"\nDataset Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    
    print("\n" + "="*80)
    print("COLUMN NAMES")
    print("="*80)
    print("\nAll columns:")
    for i, col in enumerate(df.columns, 1):
        print(f"{i:3d}. {col}")
    
    print("\n" + "="*80)
    print("DATA TYPES")
    print("="*80)
    print(df.dtypes.value_counts())
    
    print("\n" + "="*80)
    print("MISSING VALUES")
    print("="*80)
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_df = pd.DataFrame({
        'Column': missing.index,
        'Missing Count': missing.values,
        'Percentage': missing_pct.values
    })
    missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values('Missing Count', ascending=False)
    
    if len(missing_df) > 0:
        print(f"\nColumns with missing values ({len(missing_df)}):")
        print(missing_df.to_string(index=False))
    else:
        print("\n✓ No missing values found!")
    
    print("\n" + "="*80)
    print("TARGET VARIABLE")
    print("="*80)
    if 'SalePrice' in df.columns:
        print("\n✓ Target column 'SalePrice' found!")
        print(f"\nSalePrice Statistics:")
        print(df['SalePrice'].describe())
        print(f"\nMin: ${df['SalePrice'].min():,.2f}")
        print(f"Max: ${df['SalePrice'].max():,.2f}")
        print(f"Mean: ${df['SalePrice'].mean():,.2f}")
        print(f"Median: ${df['SalePrice'].median():,.2f}")
    else:
        print("\n⚠ Target column 'SalePrice' not found!")
        print("Available columns that might be the target:")
        potential_targets = [col for col in df.columns if 'price' in col.lower() or 'sale' in col.lower()]
        if potential_targets:
            print(potential_targets)
        else:
            print("None found. Please check the dataset.")
    
    print("\n" + "="*80)
    print("SAMPLE DATA")
    print("="*80)
    print("\nFirst 5 rows:")
    print(df.head())
    
    print("\n" + "="*80)
    print("NUMERICAL COLUMNS")
    print("="*80)
    numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    print(f"\nFound {len(numerical_cols)} numerical columns")
    if len(numerical_cols) <= 20:
        print(numerical_cols)
    else:
        print(f"First 20: {numerical_cols[:20]}")
    
    print("\n" + "="*80)
    print("CATEGORICAL COLUMNS")
    print("="*80)
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    print(f"\nFound {len(categorical_cols)} categorical columns")
    if len(categorical_cols) <= 20:
        print(categorical_cols)
    else:
        print(f"First 20: {categorical_cols[:20]}")
    
    # Save column list to file
    with open('regression/column_list.txt', 'w') as f:
        f.write("DATASET COLUMNS\n")
        f.write("="*80 + "\n\n")
        f.write("NUMERICAL COLUMNS:\n")
        for col in numerical_cols:
            f.write(f"  - {col}\n")
        f.write(f"\nCATEGORICAL COLUMNS:\n")
        for col in categorical_cols:
            f.write(f"  - {col}\n")
    
    print("\n✓ Column list saved to: regression/column_list.txt")
    print("\n" + "="*80)
    print("INSPECTION COMPLETE")
    print("="*80)

if __name__ == "__main__":
    inspect_dataset()






