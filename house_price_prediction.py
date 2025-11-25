"""
House Price Prediction Using Regression Models
Author: Anwar Gashaw
ID: GSR/8817/18

This script implements a complete Machine Learning pipeline for house price prediction
following the ML Process steps outlined in the assignment.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
import pickle
import os
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# ============================================================================
# STEP 1: PROBLEM DEFINITION
# ============================================================================
"""
Problem Statement:
Accurately estimating house prices is essential for homeowners, buyers, real estate 
investors, and financial institutions. However, housing markets are influenced by 
numerous factors including location, building materials, size, age, and neighborhood 
conditions making price prediction a complex task.

Goal: Regression (predicting continuous values - house prices)

Success Criteria:
- R² Score > 0.85 (explain at least 85% of variance)
- RMSE < 30,000 (root mean squared error)
- MAE < 20,000 (mean absolute error)
"""

# ============================================================================
# STEP 2: DATA COLLECTION
# ============================================================================
def load_data(data_path='regretion data_set/boston.csv', use_splits=False):
    """
    Load the Boston Housing dataset.
    Dataset: Boston Housing Dataset (boston.csv)
    
    Args:
        data_path: Path to Boston dataset
        use_splits: If True, use pre-split data from 'regretion data_set/splits/' folder
    """
    print("="*80)
    print("STEP 2: DATA COLLECTION")
    print("="*80)
    
    # Check if pre-split data exists
    if use_splits:
        split_dir = 'regretion data_set/splits'
        train_split = os.path.join(split_dir, 'train_split.csv')
        val_split = os.path.join(split_dir, 'validation_split.csv')
        test_split = os.path.join(split_dir, 'test_split.csv')
        
        if all(os.path.exists(f) for f in [train_split, val_split, test_split]):
            print("✓ Using pre-split data from splits folder")
            train_df = pd.read_csv(train_split)
            val_df = pd.read_csv(val_split)
            test_df = pd.read_csv(test_split)
            print(f"✓ Training: {train_df.shape[0]} samples")
            print(f"✓ Validation: {val_df.shape[0]} samples")
            print(f"✓ Test: {test_df.shape[0]} samples")
            return train_df, val_df, test_df
    
    # Load original data
    try:
        df = pd.read_csv(data_path)
        print(f"✓ Dataset loaded: {df.shape[0]} samples, {df.shape[1]} features")
        print(f"✓ Target variable: MEDV (Median value of owner-occupied homes in $1000's)")
        return df, None, None
    except FileNotFoundError:
        print(f"⚠ Dataset file not found at: {data_path}")
        print("Please ensure boston.csv is in the 'regretion data_set/' folder")
        print("\nAlternatively, run: python prepare_data_splits.py to create data splits first")
        return None, None, None

# ============================================================================
# STEP 3: DATA EXPLORATION AND PREPARATION
# ============================================================================
def exploratory_data_analysis(df):
    """
    Perform Exploratory Data Analysis (EDA)
    """
    print("\n" + "="*80)
    print("STEP 3: DATA EXPLORATION AND PREPARATION")
    print("="*80)
    
    print("\n--- Dataset Overview ---")
    print(f"Shape: {df.shape}")
    print(f"\nFirst few rows:")
    print(df.head())
    
    print(f"\n--- Data Types ---")
    print(df.dtypes.value_counts())
    
    print(f"\n--- Missing Values ---")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_df = pd.DataFrame({
        'Missing Count': missing,
        'Percentage': missing_pct
    })
    missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values('Missing Count', ascending=False)
    if len(missing_df) > 0:
        print(missing_df.head(20))
    else:
        print("No missing values found!")
    
    print(f"\n--- Statistical Summary ---")
    print(df.describe())
    
    # Visualizations
    target_col = 'MEDV' if 'MEDV' in df.columns else ('SalePrice' if 'SalePrice' in df.columns else None)
    if target_col:
        print("\n--- Creating Visualizations ---")
        
        # Distribution of target variable
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 3, 1)
        plt.hist(df[target_col], bins=50, edgecolor='black')
        plt.title(f'Distribution of {target_col}')
        plt.xlabel(f'{target_col} ($1000s)' if target_col == 'MEDV' else f'{target_col} ($)')
        plt.ylabel('Frequency')
        
        plt.subplot(1, 3, 2)
        if df[target_col].min() > 0:
            plt.hist(np.log1p(df[target_col]), bins=50, edgecolor='black', color='green')
            plt.title(f'Log-Transformed {target_col} Distribution')
            plt.xlabel(f'Log({target_col})')
        else:
            plt.hist(df[target_col], bins=50, edgecolor='black', color='green')
            plt.title(f'{target_col} Distribution (No Transform)')
            plt.xlabel(target_col)
        plt.ylabel('Frequency')
        
        plt.subplot(1, 3, 3)
        plt.boxplot(df[target_col])
        plt.title(f'{target_col} Box Plot')
        plt.ylabel(f'{target_col} ($1000s)' if target_col == 'MEDV' else f'{target_col} ($)')
        
        plt.tight_layout()
        plt.savefig('eda_target_distribution.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: eda_target_distribution.png")
        plt.close()
        
        # Correlation heatmap for numerical features
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) > 1:
            corr_matrix = df[numerical_cols].corr()
            top_corr = corr_matrix[target_col].sort_values(ascending=False).head(15)
            
            plt.figure(figsize=(10, 8))
            sns.heatmap(df[list(top_corr.index)].corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0)
            plt.title(f'Correlation Heatmap - Top Features with {target_col}')
            plt.tight_layout()
            plt.savefig('eda_correlation_heatmap.png', dpi=300, bbox_inches='tight')
            print("✓ Saved: eda_correlation_heatmap.png")
            plt.close()
    
    return df

def data_cleaning(df):
    """
    Handle missing values, remove duplicates, and address outliers
    """
    print("\n--- Data Cleaning ---")
    original_shape = df.shape
    
    # Remove duplicates
    df = df.drop_duplicates()
    print(f"Duplicates removed: {original_shape[0] - df.shape[0]} rows")
    
    # Handle missing values
    # For numerical columns, fill with median
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    for col in numerical_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)
    
    # For categorical columns, fill with mode or 'None'
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].mode()[0] if len(df[col].mode()) > 0 else 'None', inplace=True)
    
    print(f"✓ Missing values handled")
    print(f"Final shape: {df.shape}")
    
    return df

def feature_engineering(df):
    """
    Create new features from existing ones, encode categorical variables, scale numerical features
    """
    print("\n--- Feature Engineering ---")
    
    # Boston dataset specific feature engineering
    # Create new features from existing ones
    if 'RM' in df.columns and 'LSTAT' in df.columns:
        df['RM_LSTAT'] = df['RM'] * df['LSTAT']
        print("✓ Created: RM_LSTAT (RM * LSTAT)")
    
    if 'NOX' in df.columns and 'AGE' in df.columns:
        df['NOX_AGE'] = df['NOX'] * df['AGE']
        print("✓ Created: NOX_AGE (NOX * AGE)")
    
    if 'TAX' in df.columns and 'RAD' in df.columns:
        df['TAX_RAD'] = df['TAX'] / (df['RAD'] + 1)
        print("✓ Created: TAX_RAD (TAX / RAD)")
    
    if 'CRIM' in df.columns and 'ZN' in df.columns:
        df['CRIM_ZN'] = df['CRIM'] * (df['ZN'] + 1)
        print("✓ Created: CRIM_ZN (CRIM * ZN)")
    
    if 'INDUS' in df.columns and 'NOX' in df.columns:
        df['INDUS_NOX'] = df['INDUS'] * df['NOX']
        print("✓ Created: INDUS_NOX (INDUS * NOX)")
    
    # Encode categorical variables (CHAS is binary, but we'll keep it as is)
    categorical_cols = df.select_dtypes(include=['object']).columns
    label_encoders = {}
    
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
        print(f"✓ Encoded: {col}")
    
    print(f"✓ Feature engineering complete. Total features: {df.shape[1]}")
    
    return df, label_encoders

# Note: Data splitting is done separately using split_data_simple.py
# This function is kept for backward compatibility but should not be used
# when pre-split data is available

# ============================================================================
# STEP 4: ALGORITHM SELECTION
# ============================================================================
"""
Selected Algorithms:
1. Linear Regression - Baseline model, interpretable
2. Ridge Regression - Handles multicollinearity
3. Lasso Regression - Feature selection through regularization
4. Random Forest Regressor - Non-linear relationships, feature importance
5. Gradient Boosting Regressor - Strong performance, handles complex patterns

Rationale:
- Multiple algorithms to compare performance
- Balance between interpretability and accuracy
- Ensemble methods for better generalization
"""

# ============================================================================
# STEP 5: MODEL DEVELOPMENT AND TRAINING
# ============================================================================
def train_models(X_train, y_train):
    """
    Train multiple regression models
    """
    print("\n" + "="*80)
    print("STEP 5: MODEL DEVELOPMENT AND TRAINING")
    print("="*80)
    
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Lasso Regression': Lasso(alpha=1.0),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    
    trained_models = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model
        print(f"✓ {name} trained successfully")
    
    return trained_models

# ============================================================================
# STEP 6: MODEL EVALUATION AND HYPERPARAMETER TUNING
# ============================================================================
def evaluate_models(models, X_val, y_val):
    """
    Evaluate models on validation set
    """
    print("\n" + "="*80)
    print("STEP 6: MODEL EVALUATION AND HYPERPARAMETER TUNING")
    print("="*80)
    
    results = {}
    
    for name, model in models.items():
        y_pred = model.predict(X_val)
        
        # Convert back from log scale
        y_val_actual = np.expm1(y_val)
        y_pred_actual = np.expm1(y_pred)
        
        mse = mean_squared_error(y_val_actual, y_pred_actual)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_val_actual, y_pred_actual)
        r2 = r2_score(y_val_actual, y_pred_actual)
        
        results[name] = {
            'RMSE': rmse,
            'MAE': mae,
            'R²': r2,
            'MSE': mse
        }
        
        print(f"\n{name}:")
        print(f"  RMSE: ${rmse:,.2f}")
        print(f"  MAE: ${mae:,.2f}")
        print(f"  R² Score: {r2:.4f}")
    
    # Create comparison DataFrame
    results_df = pd.DataFrame(results).T
    results_df = results_df.sort_values('R²', ascending=False)
    
    print("\n--- Model Comparison ---")
    print(results_df)
    
    # Visualize results
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    results_df['R²'].plot(kind='barh')
    plt.title('R² Score Comparison')
    plt.xlabel('R² Score')
    plt.tight_layout()
    
    plt.subplot(1, 2, 2)
    results_df['RMSE'].plot(kind='barh', color='orange')
    plt.title('RMSE Comparison')
    plt.xlabel('RMSE ($)')
    plt.tight_layout()
    
    plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
    print("\n✓ Saved: model_comparison.png")
    plt.close()
    
    return results_df, results

def hyperparameter_tuning(X_train, y_train, X_val, y_val):
    """
    Perform hyperparameter tuning using Grid Search and Random Search
    """
    print("\n--- Hyperparameter Tuning ---")
    
    # Random Forest Hyperparameter Tuning
    print("\nTuning Random Forest Regressor...")
    rf_param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10]
    }
    
    rf_base = RandomForestRegressor(random_state=42, n_jobs=-1)
    rf_grid = RandomizedSearchCV(
        rf_base, rf_param_grid, n_iter=20, cv=5, 
        scoring='neg_mean_squared_error', n_jobs=-1, random_state=42
    )
    rf_grid.fit(X_train, y_train)
    
    print(f"Best parameters: {rf_grid.best_params_}")
    print(f"Best CV score: {-rf_grid.best_score_:.4f}")
    
    # Gradient Boosting Hyperparameter Tuning
    print("\nTuning Gradient Boosting Regressor...")
    gb_param_grid = {
        'n_estimators': [100, 200],
        'learning_rate': [0.01, 0.1, 0.2],
        'max_depth': [3, 5, 7]
    }
    
    gb_base = GradientBoostingRegressor(random_state=42)
    gb_grid = RandomizedSearchCV(
        gb_base, gb_param_grid, n_iter=15, cv=5,
        scoring='neg_mean_squared_error', n_jobs=-1, random_state=42
    )
    gb_grid.fit(X_train, y_train)
    
    print(f"Best parameters: {gb_grid.best_params_}")
    print(f"Best CV score: {-gb_grid.best_score_:.4f}")
    
    # Evaluate tuned models
    tuned_models = {
        'Random Forest (Tuned)': rf_grid.best_estimator_,
        'Gradient Boosting (Tuned)': gb_grid.best_estimator_
    }
    
    return tuned_models

def plot_predictions(model, X_val, y_val, model_name):
    """
    Plot actual vs predicted values
    """
    y_pred = model.predict(X_val)
    
    y_val_actual = np.expm1(y_val)
    y_pred_actual = np.expm1(y_pred)
    
    plt.figure(figsize=(10, 6))
    plt.scatter(y_val_actual, y_pred_actual, alpha=0.5)
    plt.plot([y_val_actual.min(), y_val_actual.max()], 
             [y_val_actual.min(), y_val_actual.max()], 'r--', lw=2)
    plt.xlabel('Actual Sale Price ($)')
    plt.ylabel('Predicted Sale Price ($)')
    plt.title(f'{model_name} - Actual vs Predicted')
    plt.tight_layout()
    plt.savefig(f'predictions_{model_name.replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
    plt.close()

# ============================================================================
# STEP 8: MODEL TESTING AND DEPLOYMENT
# ============================================================================
def test_final_model(model, X_test, y_test, model_name):
    """
    Evaluate final model on test dataset
    """
    print("\n" + "="*80)
    print("STEP 8: MODEL TESTING")
    print("="*80)
    
    y_pred = model.predict(X_test)
    
    # Convert back from log scale
    y_test_actual = np.expm1(y_test)
    y_pred_actual = np.expm1(y_pred)
    
    mse = mean_squared_error(y_test_actual, y_pred_actual)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test_actual, y_pred_actual)
    r2 = r2_score(y_test_actual, y_pred_actual)
    
    print(f"\nFinal Test Results for {model_name}:")
    print(f"  RMSE: ${rmse:,.2f}")
    print(f"  MAE: ${mae:,.2f}")
    print(f"  R² Score: {r2:.4f}")
    
    # Check success criteria (adjusted for Boston dataset - MEDV is in $1000s)
    print("\n--- Success Criteria Check ---")
    print(f"R² > 0.85: {'✓ PASSED' if r2 > 0.85 else '✗ FAILED'} (R² = {r2:.4f})")
    # For Boston dataset, RMSE and MAE thresholds adjusted (MEDV is in $1000s)
    rmse_threshold = 5.0  # $5000 in actual dollars
    mae_threshold = 3.5   # $3500 in actual dollars
    print(f"RMSE < {rmse_threshold}: {'✓ PASSED' if rmse < rmse_threshold else '✗ FAILED'} (RMSE = ${rmse:,.2f}k)")
    print(f"MAE < {mae_threshold}: {'✓ PASSED' if mae < mae_threshold else '✗ FAILED'} (MAE = ${mae:,.2f}k)")
    
    # Plot predictions
    plot_predictions(model, X_test, y_test, model_name)
    
    return {
        'RMSE': rmse,
        'MAE': mae,
        'R²': r2,
        'MSE': mse
    }

def save_model(model, filename='best_model.pkl'):
    """
    Save the trained model for deployment
    """
    with open(filename, 'wb') as f:
        pickle.dump(model, f)
    print(f"\n✓ Model saved to {filename}")

# ============================================================================
# MAIN EXECUTION
# ============================================================================
def main():
    """
    Main function to execute the complete ML pipeline
    """
    print("\n" + "="*80)
    print("HOUSE PRICE PREDICTION - MACHINE LEARNING PIPELINE")
    print("Author: Anwar Gashaw | ID: GSR/8817/18")
    print("="*80)
    
    # Step 2: Data Collection
    # Try to use pre-split data first, otherwise load original
    train_df, val_df, test_df = load_data(use_splits=True)
    
    if train_df is None:
        # Try loading original data
        train_df, val_df, test_df = load_data(use_splits=False)
    
    if train_df is None:
        print("\n⚠ Please ensure boston.csv is in the 'regretion data_set/' folder")
        print("\nOr run: python prepare_data_splits.py to prepare the data")
        return
    
    # Process pre-split data (we always use pre-split data)
    if val_df is not None and test_df is not None:
        print("\n✓ Using pre-split data. Processing each split separately.")
        
        # Step 3: Data Exploration and Preparation (on training data only for EDA)
        print("\n--- Performing EDA on Training Data ---")
        train_df = exploratory_data_analysis(train_df)
        
        # Process all splits
        print("\n--- Processing Data Splits ---")
        train_df = data_cleaning(train_df)
        train_df, label_encoders = feature_engineering(train_df)
        
        val_df = data_cleaning(val_df)
        val_df, _ = feature_engineering(val_df)
        
        test_df = data_cleaning(test_df)
        test_df, _ = feature_engineering(test_df)
        
        # Prepare features and targets
        target_col = 'MEDV'
        X_train = train_df.drop(columns=[target_col])
        y_train = np.log1p(train_df[target_col]) if train_df[target_col].min() > 0 else train_df[target_col]
        
        X_val = val_df.drop(columns=[target_col])
        y_val = np.log1p(val_df[target_col]) if val_df[target_col].min() > 0 else val_df[target_col]
        
        X_test = test_df.drop(columns=[target_col])
        y_test = np.log1p(test_df[target_col]) if test_df[target_col].min() > 0 else test_df[target_col]
        
        print(f"\n✓ Data splits prepared:")
        print(f"  Training: {X_train.shape[0]} samples, {X_train.shape[1]} features")
        print(f"  Validation: {X_val.shape[0]} samples, {X_val.shape[1]} features")
        print(f"  Test: {X_test.shape[0]} samples, {X_test.shape[1]} features")
    else:
        print("\n⚠ ERROR: Pre-split data not found!")
        print("Please run 'python split_data_simple.py' first to create data splits.")
        print("The script requires pre-split data files:")
        print("  - regretion data_set/splits/train_split.csv")
        print("  - regretion data_set/splits/validation_split.csv")
        print("  - regretion data_set/splits/test_split.csv")
        return
    
    # Scale features
    print("\n--- Feature Scaling ---")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Save scaler for deployment
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print("✓ Scaler saved")
    
    # Step 5: Model Training
    models = train_models(X_train_scaled, y_train)
    
    # Step 6: Model Evaluation
    results_df, results = evaluate_models(models, X_val_scaled, y_val)
    
    # Hyperparameter Tuning
    tuned_models = hyperparameter_tuning(X_train_scaled, y_train, X_val_scaled, y_val)
    
    # Evaluate tuned models
    print("\n--- Evaluating Tuned Models ---")
    tuned_results_df, _ = evaluate_models(tuned_models, X_val_scaled, y_val)
    
    # Select best model
    all_results = pd.concat([results_df, tuned_results_df])
    best_model_name = all_results.sort_values('R²', ascending=False).index[0]
    
    if best_model_name in models:
        best_model = models[best_model_name]
    else:
        best_model = tuned_models[best_model_name]
    
    print(f"\n✓ Best Model Selected: {best_model_name}")
    
    # Step 8: Final Testing
    test_results = test_final_model(best_model, X_test_scaled, y_test, best_model_name)
    
    # Save best model
    save_model(best_model, 'best_model.pkl')
    
    # Feature importance (if available)
    if hasattr(best_model, 'feature_importances_'):
        print("\n--- Top 10 Most Important Features ---")
        feature_importance = pd.DataFrame({
            'Feature': X_train.columns,
            'Importance': best_model.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        print(feature_importance.head(10))
        
        # Plot feature importance
        plt.figure(figsize=(10, 8))
        top_features = feature_importance.head(15)
        plt.barh(range(len(top_features)), top_features['Importance'])
        plt.yticks(range(len(top_features)), top_features['Feature'])
        plt.xlabel('Importance')
        plt.title('Top 15 Feature Importances')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: feature_importance.png")
        plt.close()
    
    print("\n" + "="*80)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*80)
    print("\nNext Steps:")
    print("1. Review the generated visualizations in the current folder")
    print("2. Run 'streamlit run app.py' to deploy the model")
    print("3. Check the documentation in README.md")

if __name__ == "__main__":
    main()


