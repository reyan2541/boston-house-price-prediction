"""
Test the trained Boston Housing Price Prediction Model
This script allows you to test the model with custom inputs or sample data
"""

import pandas as pd
import numpy as np
import pickle
import os

def load_model_and_scaler():
    """Load the trained model and scaler"""
    try:
        with open('best_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        print("✓ Model and scaler loaded successfully")
        return model, scaler
    except FileNotFoundError as e:
        print(f"⚠ Error: {e}")
        print("Please run 'python house_price_prediction.py' first to train the model")
        return None, None

def test_with_custom_input(model, scaler):
    """Test the model with custom input values"""
    print("\n" + "="*80)
    print("TESTING WITH CUSTOM INPUT")
    print("="*80)
    
    print("\nEnter house features (or press Enter for default values):")
    
    # Get input from user or use defaults
    features = {}
    
    print("\n--- Location & Crime ---")
    features['CRIM'] = float(input("Per Capita Crime Rate (CRIM) [default: 0.5]: ") or "0.5")
    features['ZN'] = float(input("Residential Land Zoned (ZN) [default: 18.0]: ") or "18.0")
    features['INDUS'] = float(input("Non-Retail Business Acres (INDUS) [default: 10.0]: ") or "10.0")
    features['CHAS'] = int(input("Charles River (CHAS: 0 or 1) [default: 0]: ") or "0")
    
    print("\n--- Environmental Factors ---")
    features['NOX'] = float(input("Nitric Oxides Concentration (NOX) [default: 0.5]: ") or "0.5")
    features['DIS'] = float(input("Distance to Employment Centers (DIS) [default: 3.0]: ") or "3.0")
    
    print("\n--- Property Characteristics ---")
    features['RM'] = float(input("Average Number of Rooms (RM) [default: 6.0]: ") or "6.0")
    features['AGE'] = float(input("Age of Property (AGE) [default: 65.0]: ") or "65.0")
    
    print("\n--- Accessibility & Taxes ---")
    features['RAD'] = int(input("Radial Highway Index (RAD) [default: 5]: ") or "5")
    features['TAX'] = float(input("Property Tax Rate (TAX) [default: 300.0]: ") or "300.0")
    
    print("\n--- Neighborhood Quality ---")
    features['PTRATIO'] = float(input("Pupil-Teacher Ratio (PTRATIO) [default: 18.0]: ") or "18.0")
    features['B'] = float(input("B [default: 350.0]: ") or "350.0")
    features['LSTAT'] = float(input("Lower Status Population % (LSTAT) [default: 12.0]: ") or "12.0")
    
    # Create derived features
    features['RM_LSTAT'] = features['RM'] * features['LSTAT']
    features['NOX_AGE'] = features['NOX'] * features['AGE']
    features['TAX_RAD'] = features['TAX'] / (features['RAD'] + 1)
    features['CRIM_ZN'] = features['CRIM'] * (features['ZN'] + 1)
    features['INDUS_NOX'] = features['INDUS'] * features['NOX']
    
    # Prepare input
    feature_order = [
        'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS', 
        'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT',
        'RM_LSTAT', 'NOX_AGE', 'TAX_RAD', 'CRIM_ZN', 'INDUS_NOX'
    ]
    
    input_data = [features[col] for col in feature_order]
    input_df = pd.DataFrame([input_data], columns=feature_order)
    
    # Scale and predict
    input_scaled = scaler.transform(input_df)
    prediction_log = model.predict(input_scaled)[0]
    prediction = np.expm1(prediction_log) if prediction_log > 0 else prediction_log
    
    print("\n" + "="*80)
    print("PREDICTION RESULT")
    print("="*80)
    print(f"\nPredicted House Price: ${prediction:,.2f}k")
    print(f"Actual Price: ${prediction * 1000:,.2f}")
    print(f"\nEstimated Range: ${prediction * 0.9:,.2f}k - ${prediction * 1.1:,.2f}k")
    print(f"(${prediction * 900:,.0f} - ${prediction * 1100:,.0f})")
    
    return prediction

def test_with_sample_data(model, scaler):
    """Test the model with sample data from the test set"""
    print("\n" + "="*80)
    print("TESTING WITH SAMPLE DATA FROM TEST SET")
    print("="*80)
    
    # Load test data
    test_path = 'regretion data_set/splits/test_split.csv'
    if not os.path.exists(test_path):
        print(f"⚠ Test data not found at: {test_path}")
        return
    
    test_df = pd.read_csv(test_path)
    print(f"\n✓ Loaded test data: {len(test_df)} samples")
    
    # Take a few samples
    num_samples = min(5, len(test_df))
    samples = test_df.sample(n=num_samples, random_state=42)
    
    print(f"\nTesting on {num_samples} random samples from test set:")
    print("="*80)
    
    predictions = []
    actuals = []
    
    for idx, row in samples.iterrows():
        # Prepare features
        target_col = 'MEDV'
        features = row.drop(target_col)
        
        # Create derived features
        features_dict = features.to_dict()
        features_dict['RM_LSTAT'] = features_dict['RM'] * features_dict['LSTAT']
        features_dict['NOX_AGE'] = features_dict['NOX'] * features_dict['AGE']
        features_dict['TAX_RAD'] = features_dict['TAX'] / (features_dict['RAD'] + 1)
        features_dict['CRIM_ZN'] = features_dict['CRIM'] * (features_dict['ZN'] + 1)
        features_dict['INDUS_NOX'] = features_dict['INDUS'] * features_dict['NOX']
        
        # Prepare input
        feature_order = [
            'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS', 
            'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT',
            'RM_LSTAT', 'NOX_AGE', 'TAX_RAD', 'CRIM_ZN', 'INDUS_NOX'
        ]
        
        input_data = [features_dict[col] for col in feature_order]
        input_df = pd.DataFrame([input_data], columns=feature_order)
        
        # Scale and predict
        input_scaled = scaler.transform(input_df)
        prediction_log = model.predict(input_scaled)[0]
        prediction = np.expm1(prediction_log) if prediction_log > 0 else prediction_log
        
        actual = row[target_col]
        error = abs(prediction - actual)
        error_pct = (error / actual) * 100 if actual > 0 else 0
        
        predictions.append(prediction)
        actuals.append(actual)
        
        print(f"\nSample {idx}:")
        print(f"  Actual Price:    ${actual:,.2f}k (${actual*1000:,.0f})")
        print(f"  Predicted Price:  ${prediction:,.2f}k (${prediction*1000:,.0f})")
        print(f"  Error:            ${error:,.2f}k ({error_pct:.1f}%)")
        print(f"  Status:           {'✓ Good' if error < 3.0 else '⚠ High Error'}")
    
    # Summary statistics
    errors = [abs(p - a) for p, a in zip(predictions, actuals)]
    avg_error = np.mean(errors)
    max_error = np.max(errors)
    min_error = np.min(errors)
    
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    print(f"Average Error: ${avg_error:,.2f}k")
    print(f"Maximum Error: ${max_error:,.2f}k")
    print(f"Minimum Error: ${min_error:,.2f}k")

def test_with_csv_file(model, scaler):
    """Test the model with a CSV file containing features"""
    print("\n" + "="*80)
    print("TESTING WITH CSV FILE")
    print("="*80)
    
    csv_path = input("\nEnter path to CSV file (or press Enter to skip): ").strip()
    if not csv_path:
        return
    
    if not os.path.exists(csv_path):
        print(f"⚠ File not found: {csv_path}")
        return
    
    try:
        df = pd.read_csv(csv_path)
        print(f"\n✓ Loaded {len(df)} samples from {csv_path}")
        
        # Check required columns
        required_cols = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS', 
                        'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            print(f"⚠ Missing required columns: {', '.join(missing_cols)}")
            return
        
        # Create derived features
        df['RM_LSTAT'] = df['RM'] * df['LSTAT']
        df['NOX_AGE'] = df['NOX'] * df['AGE']
        df['TAX_RAD'] = df['TAX'] / (df['RAD'] + 1)
        df['CRIM_ZN'] = df['CRIM'] * (df['ZN'] + 1)
        df['INDUS_NOX'] = df['INDUS'] * df['NOX']
        
        # Prepare features
        feature_order = [
            'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS', 
            'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT',
            'RM_LSTAT', 'NOX_AGE', 'TAX_RAD', 'CRIM_ZN', 'INDUS_NOX'
        ]
        
        X = df[feature_order]
        X_scaled = scaler.transform(X)
        
        # Make predictions
        predictions_log = model.predict(X_scaled)
        predictions = np.expm1(predictions_log) if predictions_log.min() > 0 else predictions_log
        
        # Add predictions to dataframe
        df['Predicted_MEDV'] = predictions
        df['Predicted_Price_$'] = predictions * 1000
        
        # Display results
        print("\n" + "="*80)
        print("PREDICTIONS")
        print("="*80)
        print(df[['Predicted_MEDV', 'Predicted_Price_$']].to_string())
        
        # Save results
        output_path = csv_path.replace('.csv', '_predictions.csv')
        df.to_csv(output_path, index=False)
        print(f"\n✓ Predictions saved to: {output_path}")
        
    except Exception as e:
        print(f"⚠ Error processing file: {e}")

def main():
    """Main function to test the model"""
    print("="*80)
    print("BOSTON HOUSING PRICE PREDICTION - MODEL TESTING")
    print("="*80)
    
    # Load model
    model, scaler = load_model_and_scaler()
    if model is None or scaler is None:
        return
    
    while True:
        print("\n" + "="*80)
        print("TESTING OPTIONS")
        print("="*80)
        print("1. Test with custom input (manual entry)")
        print("2. Test with sample data from test set")
        print("3. Test with CSV file")
        print("4. Exit")
        
        choice = input("\nSelect an option (1-4): ").strip()
        
        if choice == '1':
            test_with_custom_input(model, scaler)
        elif choice == '2':
            test_with_sample_data(model, scaler)
        elif choice == '3':
            test_with_csv_file(model, scaler)
        elif choice == '4':
            print("\nExiting...")
            break
        else:
            print("⚠ Invalid option. Please select 1-4.")

if __name__ == "__main__":
    main()





