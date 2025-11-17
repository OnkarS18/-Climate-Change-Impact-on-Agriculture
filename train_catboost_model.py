# =======================================
#  TRAIN AND SAVE CATBOOST MODEL
# =======================================
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.ensemble import IsolationForest
from catboost import CatBoostRegressor, Pool
import warnings
warnings.filterwarnings("ignore")

print("=" * 50)
print("TRAINING HIGH-ACCURACY CATBOOST MODEL")
print("=" * 50)

# Load data
print("\n[1/6] Loading data...")
df = pd.read_csv("climate_change_impact_on_agriculture_2024.csv")
TARGET = "Crop_Yield_MT_per_HA"
df = df.dropna(subset=[TARGET]).reset_index(drop=True)
print(f"✓ Loaded {len(df):,} records")

# Basic cleaning
print("\n[2/6] Cleaning data...")
df = df.drop_duplicates()
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].astype(str).str.strip()
for col in df.select_dtypes(include=np.number).columns:
    df = df[df[col] >= 0]
print(f"✓ Cleaned to {len(df):,} records")

# Outlier removal
print("\n[3/6] Removing outliers...")
numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
iso = IsolationForest(contamination=0.03, random_state=42)
mask = iso.fit_predict(df[numeric_cols]) == 1
df = df[mask].reset_index(drop=True)
print(f"✓ Removed outliers, {len(df):,} records remaining")

# Feature engineering
print("\n[4/6] Engineering features...")
df["Temp_Anomaly"] = df["Average_Temperature_C"] - df.groupby("Region")["Average_Temperature_C"].transform("mean")
df["Rain_Anomaly"] = df["Total_Precipitation_mm"] - df.groupby("Region")["Total_Precipitation_mm"].transform("mean")
df["CO2_per_Temp"] = df["CO2_Emissions_MT"] / (df["Average_Temperature_C"] + 1)
df["Fertilizer_Efficiency"] = df["Crop_Yield_MT_per_HA"] / (df["Fertilizer_Use_KG_per_HA"] + 1)
df["Pesticide_Efficiency"] = df["Crop_Yield_MT_per_HA"] / (df["Pesticide_Use_KG_per_HA"] + 1)

crop_mapping = {
    "Wheat": "Grain",
    "Corn": "Grain",
    "Rice": "Grain",
    "Coffee": "Plantation",
    "Sugarcane": "CashCrop"
}
df["Crop_Category"] = df["Crop_Type"].map(crop_mapping)
print("✓ Created 6 engineered features")

# Fix categorical columns for CatBoost
print("\n[5/6] Preparing categorical features...")
categorical_cols = df.select_dtypes(include="object").columns.tolist()
for col in categorical_cols:
    df[col] = df[col].replace(["nan", "None", "NaN"], "Unknown")
    df[col] = df[col].fillna("Unknown")
    df[col] = df[col].astype(str)
    df[col] = df[col].astype("category")
print(f"✓ Processed {len(categorical_cols)} categorical columns")

# Train-test split
X = df.drop(columns=[TARGET])
y = df[TARGET]
cat_features = [X.columns.get_loc(col) for col in categorical_cols]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

train_pool = Pool(X_train, y_train, cat_features=cat_features)
test_pool = Pool(X_test, y_test, cat_features=cat_features)

# Train CatBoost model
print("\n[6/6] Training CatBoost model...")
print("Parameters: iterations=2000, depth=8, learning_rate=0.03")
model = CatBoostRegressor(
    iterations=2000,
    depth=8,
    learning_rate=0.03,
    loss_function="RMSE",
    l2_leaf_reg=3,
    random_seed=42,
    verbose=100
)

model.fit(train_pool)

# Evaluation
print("\n" + "=" * 50)
print("MODEL EVALUATION")
print("=" * 50)
preds = model.predict(test_pool)
mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2 = r2_score(y_test, preds)

print(f"\n📊 Test Set Performance:")
print(f"   MAE  : {mae:.4f}")
print(f"   RMSE : {rmse:.4f}")
print(f"   R²   : {r2:.4f}")

# Save model
print("\n" + "=" * 50)
model.save_model("best_cleaned_catboost_model.cbm")
print("✅ Model saved as: best_cleaned_catboost_model.cbm")
print("=" * 50)
print("\n🎉 Training complete! You can now use this model in your Streamlit app.")
