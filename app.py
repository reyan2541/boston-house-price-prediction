"""
Streamlit Web Application for Boston Housing Price Prediction
Deployment component for the ML model
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# Page configuration
st.set_page_config(
    page_title="Boston Housing Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# Title
st.title("🏠 Boston Housing Price Prediction System")
st.markdown("**Author:** Anwar Gashaw | **ID:** GSR/8817/18")
st.markdown("**Dataset:** Boston Housing Dataset")
st.markdown("---")

# Load model and scaler
@st.cache_resource
def load_model():
    """Load the trained model and scaler"""
    try:
        # Try multiple possible paths
        possible_paths = [
            ('best_model.pkl', 'scaler.pkl'),  # If running from regression directory
            ('regression/best_model.pkl', 'regression/scaler.pkl'),  # If running from parent directory
        ]
        
        for model_path, scaler_path in possible_paths:
            if os.path.exists(model_path) and os.path.exists(scaler_path):
                with open(model_path, 'rb') as f:
                    model = pickle.load(f)
                with open(scaler_path, 'rb') as f:
                    scaler = pickle.load(f)
                return model, scaler
        
        # If no files found, show error
        st.error("Model files not found. Please run house_price_prediction.py first to train the model.")
        st.info("Looking for: best_model.pkl and scaler.pkl in current directory or regression/ subdirectory")
        return None, None
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None

model, scaler = load_model()

if model is not None:
    # Sidebar for input features
    st.sidebar.header("📊 Enter House Features")
    
    st.sidebar.subheader("Location & Crime")
    features = {}
    features['CRIM'] = st.sidebar.number_input(
        "Per Capita Crime Rate (CRIM)", 
        min_value=0.0, 
        value=0.5, 
        step=0.1,
        help="Crime rate by town"
    )
    features['ZN'] = st.sidebar.number_input(
        "Residential Land Zoned (ZN)", 
        min_value=0.0, 
        value=18.0, 
        step=1.0,
        help="Proportion of residential land zoned for lots over 25,000 sq.ft."
    )
    features['INDUS'] = st.sidebar.number_input(
        "Non-Retail Business Acres (INDUS)", 
        min_value=0.0, 
        value=10.0, 
        step=0.5,
        help="Proportion of non-retail business acres per town"
    )
    features['CHAS'] = st.sidebar.selectbox(
        "Charles River (CHAS)", 
        options=[0, 1],
        index=0,
        help="1 if tract bounds river; 0 otherwise"
    )
    
    st.sidebar.subheader("Environmental Factors")
    features['NOX'] = st.sidebar.number_input(
        "Nitric Oxides Concentration (NOX)", 
        min_value=0.0, 
        max_value=1.0, 
        value=0.5, 
        step=0.01,
        help="Parts per 10 million"
    )
    features['DIS'] = st.sidebar.number_input(
        "Distance to Employment Centers (DIS)", 
        min_value=0.0, 
        value=3.0, 
        step=0.1,
        help="Weighted distances to five Boston employment centres"
    )
    
    st.sidebar.subheader("Property Characteristics")
    features['RM'] = st.sidebar.number_input(
        "Average Number of Rooms (RM)", 
        min_value=0.0, 
        max_value=10.0, 
        value=6.0, 
        step=0.1,
        help="Average number of rooms per dwelling"
    )
    features['AGE'] = st.sidebar.number_input(
        "Age of Property (AGE)", 
        min_value=0.0, 
        max_value=100.0, 
        value=65.0, 
        step=1.0,
        help="Proportion of owner-occupied units built prior to 1940"
    )
    
    st.sidebar.subheader("Accessibility & Taxes")
    features['RAD'] = st.sidebar.number_input(
        "Radial Highway Index (RAD)", 
        min_value=1, 
        max_value=24, 
        value=5, 
        step=1,
        help="Index of accessibility to radial highways"
    )
    features['TAX'] = st.sidebar.number_input(
        "Property Tax Rate (TAX)", 
        min_value=0.0, 
        value=300.0, 
        step=10.0,
        help="Full-value property-tax rate per $10,000"
    )
    
    st.sidebar.subheader("Neighborhood Quality")
    features['PTRATIO'] = st.sidebar.number_input(
        "Pupil-Teacher Ratio (PTRATIO)", 
        min_value=0.0, 
        max_value=25.0, 
        value=18.0, 
        step=0.1,
        help="Pupil-teacher ratio by town"
    )
    features['B'] = st.sidebar.number_input(
        "B (B)", 
        min_value=0.0, 
        max_value=400.0, 
        value=350.0, 
        step=10.0,
        help="1000(Bk - 0.63)^2 where Bk is proportion of blacks by town"
    )
    features['LSTAT'] = st.sidebar.number_input(
        "Lower Status Population % (LSTAT)", 
        min_value=0.0, 
        max_value=100.0, 
        value=12.0, 
        step=0.5,
        help="Percentage lower status of the population"
    )
    
    # Create derived features (matching feature_engineering function)
    features['RM_LSTAT'] = features['RM'] * features['LSTAT']
    features['NOX_AGE'] = features['NOX'] * features['AGE']
    features['TAX_RAD'] = features['TAX'] / (features['RAD'] + 1)
    features['CRIM_ZN'] = features['CRIM'] * (features['ZN'] + 1)
    features['INDUS_NOX'] = features['INDUS'] * features['NOX']
    
    # Prediction button
    if st.sidebar.button("🔮 Predict Price", type="primary"):
        try:
            # Create DataFrame with features in the correct order
            # Order should match training data (all original features + derived features)
            feature_order = [
                'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS', 
                'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT',
                'RM_LSTAT', 'NOX_AGE', 'TAX_RAD', 'CRIM_ZN', 'INDUS_NOX'
            ]
            
            input_data = [features[col] for col in feature_order]
            input_df = pd.DataFrame([input_data], columns=feature_order)
            
            # Scale features
            input_scaled = scaler.transform(input_df)
            
            # Make prediction
            prediction_log = model.predict(input_scaled)[0]
            
            # Convert from log scale (if log transform was used)
            if prediction_log > 0:
                prediction = np.expm1(prediction_log)
            else:
                prediction = prediction_log
            
            # Display result (MEDV is in $1000s)
            st.success(f"### Predicted House Price: **${prediction:,.2f}k**")
            st.info(f"**Actual Price:** ${prediction * 1000:,.2f}")
            
            # Show confidence interval
            lower_bound = prediction * 0.9
            upper_bound = prediction * 1.1
            st.info(f"**Estimated Range:** ${lower_bound:,.2f}k - ${upper_bound:,.2f}k (${lower_bound*1000:,.0f} - ${upper_bound*1000:,.0f})")
            
        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")
            st.info("Please ensure all features match the training data format.")
            st.code(str(e))
    
    # Main content area
    st.header("📈 Model Information")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Model Type", "Regression")
    
    with col2:
        st.metric("Target", "MEDV ($1000s)")
    
    with col3:
        st.metric("Status", "✅ Ready")
    
    st.markdown("---")
    
    st.subheader("📋 Instructions")
    st.markdown("""
    1. **Enter House Features**: Use the sidebar to input all 13 Boston Housing features
    2. **Click Predict**: Press the "Predict Price" button to get the estimated price
    3. **Review Results**: The predicted price will be displayed in thousands of dollars ($k) and actual dollars
    
    **Note**: 
    - MEDV (Median Value) is in thousands of dollars
    - All features are automatically used to create derived features for better predictions
    - The model uses the same feature engineering as during training
    """)
    
    st.markdown("---")
    
    st.subheader("📊 Model Performance Metrics")
    st.info("""
    **Success Criteria (Boston Dataset):**
    - R² Score > 0.85
    - RMSE < 5.0 ($5,000 in actual dollars)
    - MAE < 3.5 ($3,500 in actual dollars)
    
    Check the model evaluation results in the training script output.
    """)
    
    # Feature descriptions
    st.markdown("---")
    st.subheader("📖 Feature Descriptions")
    with st.expander("View Feature Descriptions"):
        st.markdown("""
        - **CRIM**: Per capita crime rate by town
        - **ZN**: Proportion of residential land zoned for lots over 25,000 sq.ft.
        - **INDUS**: Proportion of non-retail business acres per town
        - **CHAS**: Charles River dummy variable (1 if tract bounds river; 0 otherwise)
        - **NOX**: Nitric oxides concentration (parts per 10 million)
        - **RM**: Average number of rooms per dwelling
        - **AGE**: Proportion of owner-occupied units built prior to 1940
        - **DIS**: Weighted distances to five Boston employment centres
        - **RAD**: Index of accessibility to radial highways
        - **TAX**: Full-value property-tax rate per $10,000
        - **PTRATIO**: Pupil-teacher ratio by town
        - **B**: 1000(Bk - 0.63)^2 where Bk is the proportion of blacks by town
        - **LSTAT**: % lower status of the population
        """)
    
    # File upload option for batch prediction
    st.markdown("---")
    st.subheader("📁 Batch Prediction")
    uploaded_file = st.file_uploader("Upload CSV file with house features", type=['csv'])
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.write("Preview of uploaded data:")
            st.dataframe(df.head())
            
            if st.button("Predict for All Rows"):
                # Check if required columns exist
                required_cols = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS', 
                               'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT']
                missing_cols = [col for col in required_cols if col not in df.columns]
                
                if missing_cols:
                    st.error(f"Missing required columns: {', '.join(missing_cols)}")
                else:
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
                    
                    st.success(f"✅ Predictions completed for {len(df)} rows!")
                    st.dataframe(df[['Predicted_MEDV', 'Predicted_Price_$']])
                    
                    # Download button
                    csv = df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Predictions CSV",
                        data=csv,
                        file_name="boston_predictions.csv",
                        mime="text/csv"
                    )
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")
            st.code(str(e))

else:
    st.warning("""
    **Model not found!**
    
    Please run the training script first:
    ```bash
    python regression/house_price_prediction.py
    ```
    
    This will train the model and save it for deployment.
    
    **Note**: Make sure you're running the app from the project root directory.
    """)
