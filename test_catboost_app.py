"""
Quick test to verify CatBoost model integration
"""
import pandas as pd
import numpy as np
from catboost import CatBoostRegressor

print("=" * 60)
print("TESTING CATBOOST MODEL INTEGRATION")
print("=" * 60)

# Test 1: Load model
print("\n[Test 1] Loading saved model...")
try:
    model = CatBoostRegressor()
    model.load_model("best_cleaned_catboost_model.cbm")
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit(1)

# Test 2: Load data
print("\n[Test 2] Loading dataset...")
try:
    df = pd.read_csv("climate_change_impact_on_agriculture_2024.csv")
    print(f"✅ Dataset loaded: {len(df):,} records")
except Exception as e:
    print(f"❌ Error loading data: {e}")
    exit(1)

# Test 3: Prepare sample input
print("\n[Test 3] Preparing sample prediction...")
try:
    # Get a sample row
    sample = df.iloc[0:1].copy()
    
    # Add engineered features
    region_mean_temp = df[df['Region'] == sample['Region'].values[0]]['Average_Temperature_C'].mean()
    region_mean_rain = df[df['Region'] == sample['Region'].values[0]]['Total_Precipitation_mm'].mean()
    
    sample['Temp_Anomaly'] = sample['Average_Temperature_C'] - region_mean_temp
    sample['Rain_Anomaly'] = sample['Total_Precipitation_mm'] - region_mean_rain
    sample['CO2_per_Temp'] = sample['CO2_Emissions_MT'] / (sample['Average_Temperature_C'] + 1)
    sample['Fertilizer_Efficiency'] = sample['Crop_Yield_MT_per_HA'] / (sample['Fertilizer_Use_KG_per_HA'] + 1)
    sample['Pesticide_Efficiency'] = sample['Crop_Yield_MT_per_HA'] / (sample['Pesticide_Use_KG_per_HA'] + 1)
    
    crop_mapping = {
        "Wheat": "Grain",
        "Corn": "Grain",
        "Rice": "Grain",
        "Coffee": "Plantation",
        "Sugarcane": "CashCrop"
    }
    sample['Crop_Category'] = sample['Crop_Type'].map(crop_mapping)
    
    # Convert categorical columns
    categorical_cols = ['Country', 'Region', 'Crop_Type', 'Adaptation_Strategies', 'Crop_Category']
    for col in categorical_cols:
        if col in sample.columns:
            sample[col] = sample[col].astype(str).astype('category')
    
    # Remove target
    X_sample = sample.drop(columns=['Crop_Yield_MT_per_HA'])
    actual_yield = sample['Crop_Yield_MT_per_HA'].values[0]
    
    print("✅ Sample prepared successfully!")
except Exception as e:
    print(f"❌ Error preparing sample: {e}")
    exit(1)

# Test 4: Make prediction
print("\n[Test 4] Making prediction...")
try:
    prediction = model.predict(X_sample)[0]
    error = abs(prediction - actual_yield)
    error_pct = (error / actual_yield) * 100
    
    print(f"✅ Prediction successful!")
    print(f"\n   Actual Yield:    {actual_yield:.4f} MT/HA")
    print(f"   Predicted Yield: {prediction:.4f} MT/HA")
    print(f"   Error:           {error:.4f} MT/HA ({error_pct:.2f}%)")
except Exception as e:
    print(f"❌ Error making prediction: {e}")
    exit(1)

# Test 5: Model info
print("\n[Test 5] Model information...")
try:
    print(f"✅ Model type: {type(model).__name__}")
    print(f"   Feature count: {model.feature_count_}")
    print(f"   Tree count: {model.tree_count_}")
except Exception as e:
    print(f"⚠️  Could not retrieve model info: {e}")

print("\n" + "=" * 60)
print("✅ ALL TESTS PASSED!")
print("=" * 60)
print("\n🚀 Your CatBoost model is ready for the Streamlit app!")
print("   Run: streamlit run app.py")
