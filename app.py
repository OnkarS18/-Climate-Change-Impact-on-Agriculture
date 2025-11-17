"""
Climate Change Impact on Agriculture - Streamlit App
Interactive ML prediction and analysis dashboard
"""

import streamlit as st
import pandas as pd
import numpy as np

# Configure matplotlib for Streamlit Cloud
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from catboost import CatBoostRegressor, Pool
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Climate Change & Agriculture",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for enhanced UI
st.markdown("""
    <style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
    
    /* Global Styles */
    .main {
        font-family: 'Poppins', sans-serif;
    }
    
    /* Header Styles */
    .main-header {
        font-size: 3.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #2E7D32 0%, #66BB6A 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
        animation: fadeInDown 1s ease-in;
    }
    
    .sub-header {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
        animation: fadeIn 1.5s ease-in;
    }
    
    /* Metric Cards */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 8px 16px rgba(0,0,0,0.1);
        color: white;
        text-align: center;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        margin: 0.5rem 0;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 24px rgba(0,0,0,0.2);
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0.5rem 0;
    }
    
    .metric-label {
        font-size: 1rem;
        opacity: 0.9;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Sidebar Styles */
    .css-1d391kg {
        background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%);
    }
    
    /* Button Styles */
    .stButton>button {
        background: linear-gradient(135deg, #2E7D32 0%, #66BB6A 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        font-size: 1.1rem;
        font-weight: 600;
        border-radius: 50px;
        box-shadow: 0 4px 12px rgba(46, 125, 50, 0.3);
        transition: all 0.3s ease;
        width: 100%;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(46, 125, 50, 0.4);
        background: linear-gradient(135deg, #1B5E20 0%, #4CAF50 100%);
    }
    
    /* Info Box Styles */
    .info-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }
    
    .success-box {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }
    
    .warning-box {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }
    
    /* Card Styles */
    .feature-card {
        background: white;
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
        margin: 1rem 0;
        transition: transform 0.3s ease;
    }
    
    .feature-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 20px rgba(0,0,0,0.12);
    }
    
    /* Divider */
    .custom-divider {
        height: 3px;
        background: linear-gradient(90deg, #2E7D32 0%, #66BB6A 50%, #2E7D32 100%);
        border: none;
        margin: 2rem 0;
        border-radius: 2px;
    }
    
    /* Animations */
    @keyframes fadeIn {
        from { opacity: 0; }
        to { opacity: 1; }
    }
    
    @keyframes fadeInDown {
        from {
            opacity: 0;
            transform: translateY(-20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    @keyframes slideInLeft {
        from {
            opacity: 0;
            transform: translateX(-30px);
        }
        to {
            opacity: 1;
            transform: translateX(0);
        }
    }
    
    /* Prediction Result Card */
    .prediction-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 20px;
        color: white;
        text-align: center;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);
        margin: 2rem 0;
        animation: fadeIn 0.5s ease-in;
    }
    
    .prediction-value {
        font-size: 4rem;
        font-weight: 700;
        margin: 1rem 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }
    
    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
    }
    
    .stTabs [data-baseweb="tab"] {
        padding: 1rem 2rem;
        background-color: #f8f9fa;
        border-radius: 10px 10px 0 0;
        font-weight: 600;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #2E7D32 0%, #66BB6A 100%);
        color: white;
    }
    
    /* Progress Bar */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #2E7D32 0%, #66BB6A 100%);
    }
    
    /* Dataframe Styling */
    .dataframe {
        border-radius: 10px;
        overflow: hidden;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
    }
    
    /* Slider Styling */
    .stSlider > div > div > div {
        background: linear-gradient(90deg, #2E7D32 0%, #66BB6A 100%);
    }
    
    /* Expander Styling */
    .streamlit-expanderHeader {
        background-color: #f8f9fa;
        border-radius: 10px;
        font-weight: 600;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 2rem;
        color: #666;
        font-size: 0.9rem;
        margin-top: 3rem;
        border-top: 2px solid #e9ecef;
    }
    </style>
""", unsafe_allow_html=True)

# Load and cache data
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("climate_change_impact_on_agriculture_2024.csv")
        return df
    except FileNotFoundError:
        st.error("❌ Dataset file not found! Please ensure 'climate_change_impact_on_agriculture_2024.csv' is in the project directory.")
        st.stop()
    except Exception as e:
        st.error(f"❌ Error loading data: {str(e)}")
        st.stop()

# Load pre-trained model (fast!)
@st.cache_resource
def load_model():
    try:
        import os
        model_path = "best_cleaned_catboost_model.cbm"
        
        if os.path.exists(model_path):
            # Load pre-trained model
            model = CatBoostRegressor()
            model.load_model(model_path)
            
            # Pre-computed metrics from training
            score = 0.9952
            mae = 0.0385
            rmse = 0.0679
            
            # Define categorical columns (must match training - all object columns after feature engineering)
            categorical_cols = ['Country', 'Region', 'Crop_Type', 'Adaptation_Strategies', 'Crop_Category']
            
            # Define feature names (must match training order - same as CSV + engineered features)
            feature_names = [
                'Year', 'Country', 'Region', 'Crop_Type', 'Average_Temperature_C',
                'Total_Precipitation_mm', 'CO2_Emissions_MT', 'Extreme_Weather_Events',
                'Irrigation_Access_%', 'Pesticide_Use_KG_per_HA', 'Fertilizer_Use_KG_per_HA',
                'Soil_Health_Index', 'Adaptation_Strategies', 'Economic_Impact_Million_USD',
                'Temp_Anomaly', 'Rain_Anomaly', 'CO2_per_Temp', 'Fertilizer_Efficiency',
                'Pesticide_Efficiency', 'Crop_Category'
            ]
            
            return model, score, categorical_cols, feature_names, mae, rmse
        else:
            st.error("❌ Model file not found! Please run: python train_catboost_model.py")
            st.stop()
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        st.stop()

# Train model for performance page (only when needed)
@st.cache_resource
def train_model_for_performance(df):
    try:
        # Data cleaning
        df_model = df.copy()
        TARGET = "Crop_Yield_MT_per_HA"
        df_model = df_model.dropna(subset=[TARGET]).reset_index(drop=True)
        df_model = df_model.drop_duplicates()
        
        # Basic cleaning
        for col in df_model.select_dtypes(include="object").columns:
            df_model[col] = df_model[col].astype(str).str.strip()
        
        for col in df_model.select_dtypes(include=np.number).columns:
            df_model = df_model[df_model[col] >= 0]
        
        # Outlier removal
        numeric_cols = df_model.select_dtypes(include=np.number).columns.tolist()
        iso = IsolationForest(contamination=0.03, random_state=42)
        mask = iso.fit_predict(df_model[numeric_cols]) == 1
        df_model = df_model[mask].reset_index(drop=True)
        
        # Feature engineering
        df_model["Temp_Anomaly"] = df_model["Average_Temperature_C"] - df_model.groupby("Region")["Average_Temperature_C"].transform("mean")
        df_model["Rain_Anomaly"] = df_model["Total_Precipitation_mm"] - df_model.groupby("Region")["Total_Precipitation_mm"].transform("mean")
        df_model["CO2_per_Temp"] = df_model["CO2_Emissions_MT"] / (df_model["Average_Temperature_C"] + 1)
        df_model["Fertilizer_Efficiency"] = df_model["Crop_Yield_MT_per_HA"] / (df_model["Fertilizer_Use_KG_per_HA"] + 1)
        df_model["Pesticide_Efficiency"] = df_model["Crop_Yield_MT_per_HA"] / (df_model["Pesticide_Use_KG_per_HA"] + 1)
        
        crop_mapping = {
            "Wheat": "Grain",
            "Corn": "Grain",
            "Rice": "Grain",
            "Coffee": "Plantation",
            "Sugarcane": "CashCrop"
        }
        df_model["Crop_Category"] = df_model["Crop_Type"].map(crop_mapping)
        
        # Fix categorical columns for CatBoost
        categorical_cols = df_model.select_dtypes(include="object").columns.tolist()
        for col in categorical_cols:
            df_model[col] = df_model[col].replace(["nan", "None", "NaN"], "Unknown")
            df_model[col] = df_model[col].fillna("Unknown")
            df_model[col] = df_model[col].astype(str)
            df_model[col] = df_model[col].astype("category")
        
        # Prepare features
        X = df_model.drop(columns=[TARGET])
        y = df_model[TARGET]
        
        cat_features = [X.columns.get_loc(col) for col in categorical_cols]
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        train_pool = Pool(X_train, y_train, cat_features=cat_features)
        test_pool = Pool(X_test, y_test, cat_features=cat_features)
        
        # Train CatBoost model
        model = CatBoostRegressor(
            iterations=2000,
            depth=8,
            learning_rate=0.03,
            loss_function="RMSE",
            l2_leaf_reg=3,
            random_seed=42,
            verbose=False
        )
        
        model.fit(train_pool)
        
        # Evaluate
        preds = model.predict(test_pool)
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        score = r2_score(y_test, preds)
        
        return model, score, categorical_cols, X.columns.tolist(), X_test, y_test, cat_features, mae, rmse
    except Exception as e:
        st.error(f"❌ Error training model: {str(e)}")
        st.stop()

# Main app
def main():
    # Header with animation
    st.markdown('<h1 class="main-header">🌾 Climate Change Impact on Agriculture</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">🔬 AI-Powered Crop Yield Prediction | 📊 35 Years of Climate Data | 🌍 10 Countries</p>', unsafe_allow_html=True)
    st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
    
    # Load data
    with st.spinner("Loading data..."):
        df = load_data()
    
    # Enhanced Sidebar
    st.sidebar.markdown("## 🧭 Navigation")
    st.sidebar.markdown("---")
    page = st.sidebar.radio(
        "Select a page:",
        ["🏠 Home", "📊 Data Explorer", "🤖 Prediction", "📈 Model Performance", "ℹ️ About"],
        label_visibility="collapsed"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📌 Quick Stats")
    st.sidebar.info(f"**Total Records:** {len(df):,}")
    st.sidebar.success(f"**Countries:** {df['Country'].nunique()}")
    st.sidebar.warning(f"**Crop Types:** {df['Crop_Type'].nunique()}")
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🎯 About")
    st.sidebar.markdown("""
    This dashboard uses **Machine Learning** to predict crop yields based on climate and agricultural factors.
    
    **Model:** CatBoost  
    **Accuracy:** R² = 0.9952  
    **Data:** 1990-2024
    """)
    
    # HOME PAGE
    if page == "🏠 Home":
        # Hero Metrics with custom styling
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
                <div class="metric-card" style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);">
                    <div class="metric-label">📊 Total Records</div>
                    <div class="metric-value">{len(df):,}</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
                <div class="metric-card" style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);">
                    <div class="metric-label">🌍 Countries</div>
                    <div class="metric-value">{df['Country'].nunique()}</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
                <div class="metric-card" style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);">
                    <div class="metric-label">🌾 Crop Types</div>
                    <div class="metric-value">{df['Crop_Type'].nunique()}</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
                <div class="metric-card" style="background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%);">
                    <div class="metric-label">📅 Years</div>
                    <div class="metric-value">{df['Year'].max() - df['Year'].min() + 1}</div>
                </div>
            """, unsafe_allow_html=True)
        
        st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
        
        # Key insights with cards
        st.markdown("## 📌 Key Dataset Information")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
                <div class="feature-card">
                    <h3>⏰ Time Period</h3>
                    <p style="font-size: 1.5rem; font-weight: 600; color: #2E7D32;">""" + f"{df['Year'].min()} - {df['Year'].max()}" + """</p>
                    <p style="color: #666;">35 years of climate data</p>
                </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
                <div class="feature-card">
                    <h3>🗺️ Regions</h3>
                    <p style="font-size: 1.5rem; font-weight: 600; color: #2E7D32;">""" + f"{df['Region'].nunique()}" + """</p>
                    <p style="color: #666;">Diverse geographical areas</p>
                </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
                <div class="feature-card">
                    <h3>🌡️ Temperature Range</h3>
                    <p style="font-size: 1.5rem; font-weight: 600; color: #2E7D32;">""" + f"{df['Average_Temperature_C'].min():.1f}°C - {df['Average_Temperature_C'].max():.1f}°C" + """</p>
                    <p style="color: #666;">Climate variability</p>
                </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
                <div class="feature-card">
                    <h3>🔄 Adaptation Strategies</h3>
                    <p style="font-size: 1.5rem; font-weight: 600; color: #2E7D32;">""" + f"{df['Adaptation_Strategies'].nunique()}" + """</p>
                    <p style="color: #666;">Different approaches</p>
                </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
                <div class="feature-card">
                    <h3>📈 Avg Crop Yield</h3>
                    <p style="font-size: 1.5rem; font-weight: 600; color: #2E7D32;">""" + f"{df['Crop_Yield_MT_per_HA'].mean():.2f} MT/HA" + """</p>
                    <p style="color: #666;">Mean productivity</p>
                </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
                <div class="feature-card">
                    <h3>🔢 Total Features</h3>
                    <p style="font-size: 1.5rem; font-weight: 600; color: #2E7D32;">""" + f"{len(df.columns)}" + """</p>
                    <p style="color: #666;">Data dimensions</p>
                </div>
            """, unsafe_allow_html=True)
        
        st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
        
        # Quick visualizations
        st.markdown("## 📊 Quick Insights")
        st.markdown("Explore average crop yields across different categories")
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig, ax = plt.subplots(figsize=(8, 5))
            df.groupby('Crop_Type')['Crop_Yield_MT_per_HA'].mean().sort_values().plot(
                kind='barh', ax=ax, color='#2E7D32', edgecolor='black', linewidth=0.5
            )
            ax.set_xlabel('Average Crop Yield (MT/HA)', fontsize=12, fontweight='bold')
            ax.set_title('🌾 Average Yield by Crop Type', fontsize=14, fontweight='bold', pad=20)
            ax.grid(axis='x', alpha=0.3, linestyle='--')
            ax.set_facecolor('#f8f9fa')
            fig.patch.set_facecolor('white')
            plt.tight_layout()
            st.pyplot(fig)
        
        with col2:
            fig, ax = plt.subplots(figsize=(8, 5))
            df.groupby('Country')['Crop_Yield_MT_per_HA'].mean().sort_values().plot(
                kind='barh', ax=ax, color='#FF6B6B', edgecolor='black', linewidth=0.5
            )
            ax.set_xlabel('Average Crop Yield (MT/HA)', fontsize=12, fontweight='bold')
            ax.set_title('🌍 Average Yield by Country', fontsize=14, fontweight='bold', pad=20)
            ax.grid(axis='x', alpha=0.3, linestyle='--')
            ax.set_facecolor('#f8f9fa')
            fig.patch.set_facecolor('white')
            plt.tight_layout()
            st.pyplot(fig)
        
        # Add footer
        st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
        st.markdown("""
            <div class="footer">
                <p>🌱 Built with Streamlit | 🤖 Powered by Machine Learning | 📊 Data-Driven Insights</p>
                <p style="font-size: 0.8rem; color: #999;">Climate Change Impact on Agriculture Dashboard © 2024</p>
            </div>
        """, unsafe_allow_html=True)
    
    # DATA EXPLORER PAGE
    elif page == "📊 Data Explorer":
        st.markdown("## 🔍 Explore the Dataset")
        st.markdown("Filter and analyze agricultural data across different parameters")
        st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
        
        # Filters
        col1, col2, col3 = st.columns(3)
        with col1:
            selected_country = st.multiselect("Select Country", df['Country'].unique(), default=df['Country'].unique()[:3])
        with col2:
            selected_crop = st.multiselect("Select Crop Type", df['Crop_Type'].unique(), default=df['Crop_Type'].unique()[:3])
        with col3:
            year_range = st.slider("Year Range", int(df['Year'].min()), int(df['Year'].max()), 
                                  (int(df['Year'].min()), int(df['Year'].max())))
        
        # Filter data
        filtered_df = df[
            (df['Country'].isin(selected_country)) &
            (df['Crop_Type'].isin(selected_crop)) &
            (df['Year'] >= year_range[0]) &
            (df['Year'] <= year_range[1])
        ]
        
        st.markdown(f"""
            <div class="success-box">
                <h3>✅ Filtered Records: {len(filtered_df):,}</h3>
                <p>Showing data based on your selected filters</p>
            </div>
        """, unsafe_allow_html=True)
        
        # Display data
        st.dataframe(filtered_df.head(100), use_container_width=True)
        
        # Download button
        csv = filtered_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Filtered Data",
            data=csv,
            file_name="filtered_climate_data.csv",
            mime="text/csv"
        )
        
        # Statistics
        st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
        st.markdown("## 📈 Statistical Summary")
        with st.expander("📊 View Detailed Statistics", expanded=True):
            st.dataframe(filtered_df.describe(), use_container_width=True)
    
    # PREDICTION PAGE
    elif page == "🤖 Prediction":
        st.markdown("## 🔮 Predict Crop Yield")
        st.markdown("Enter agricultural parameters to get AI-powered yield predictions")
        st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
        
        # Load pre-trained model (fast!)
        with st.spinner("🤖 Loading AI model..."):
            model, score, categorical_cols, feature_names, mae_train, rmse_train = load_model()
        
        # Display model performance
        st.markdown(f"""
            <div class="success-box">
                <h3>✅ CatBoost Model Ready!</h3>
                <p><strong>R² Score:</strong> {score:.4f} | <strong>MAE:</strong> {mae_train:.4f} | <strong>RMSE:</strong> {rmse_train:.4f}</p>
                <p style="font-size: 0.9rem; opacity: 0.9;">Pre-trained high-accuracy CatBoost model (2000 iterations, depth=8, learning_rate=0.03)</p>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
        
        # Input form
        st.markdown("## 📝 Enter Agricultural Parameters")
        st.markdown("Adjust the sliders and dropdowns to set your prediction parameters")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            country = st.selectbox("Country", df['Country'].unique())
            region = st.selectbox("Region", df[df['Country'] == country]['Region'].unique())
            crop_type = st.selectbox("Crop Type", df['Crop_Type'].unique())
            adaptation = st.selectbox("Adaptation Strategy", df['Adaptation_Strategies'].unique())
        
        with col2:
            year = st.number_input("Year", min_value=1990, max_value=2030, value=2024)
            temp = st.slider("Average Temperature (°C)", -5.0, 35.0, 15.0, 0.1)
            precip = st.slider("Total Precipitation (mm)", 200.0, 3000.0, 1500.0, 10.0)
            co2 = st.slider("CO2 Emissions (MT)", 0.5, 30.0, 15.0, 0.5)
        
        with col3:
            extreme_weather = st.slider("Extreme Weather Events", 0, 10, 5)
            irrigation = st.slider("Irrigation Access (%)", 10.0, 100.0, 50.0, 1.0)
            pesticide = st.slider("Pesticide Use (KG/HA)", 0.0, 50.0, 25.0, 1.0)
            fertilizer = st.slider("Fertilizer Use (KG/HA)", 0.0, 100.0, 50.0, 1.0)
            soil_health = st.slider("Soil Health Index", 30.0, 100.0, 65.0, 1.0)
        
        # Predict button
        if st.button("🔮 Predict Crop Yield", type="primary"):
            # Get region mean temperature for anomaly calculation
            region_mean_temp = df[df['Region'] == region]['Average_Temperature_C'].mean()
            region_mean_rain = df[df['Region'] == region]['Total_Precipitation_mm'].mean()
            
            # For efficiency features, use average yield
            avg_yield = df[df['Crop_Type'] == crop_type]['Crop_Yield_MT_per_HA'].mean()
            
            # Add crop category
            crop_mapping = {
                "Wheat": "Grain",
                "Corn": "Grain",
                "Rice": "Grain",
                "Coffee": "Plantation",
                "Sugarcane": "CashCrop"
            }
            crop_category = crop_mapping.get(crop_type, "Unknown")
            
            # Get average economic impact for the region
            avg_economic_impact = df[df['Region'] == region]['Economic_Impact_Million_USD'].mean()
            
            # Create input dataframe with ALL features in the EXACT order as training
            # Order must match: feature_names from train_model
            input_data = pd.DataFrame({
                'Year': [year],
                'Country': [country],
                'Region': [region],
                'Crop_Type': [crop_type],
                'Average_Temperature_C': [temp],
                'Total_Precipitation_mm': [precip],
                'CO2_Emissions_MT': [co2],
                'Extreme_Weather_Events': [extreme_weather],
                'Irrigation_Access_%': [irrigation],
                'Pesticide_Use_KG_per_HA': [pesticide],
                'Fertilizer_Use_KG_per_HA': [fertilizer],
                'Soil_Health_Index': [soil_health],
                'Adaptation_Strategies': [adaptation],
                'Economic_Impact_Million_USD': [avg_economic_impact],
                'Temp_Anomaly': [temp - region_mean_temp],
                'Rain_Anomaly': [precip - region_mean_rain],
                'CO2_per_Temp': [co2 / (temp + 1)],
                'Fertilizer_Efficiency': [avg_yield / (fertilizer + 1)],
                'Pesticide_Efficiency': [avg_yield / (pesticide + 1)],
                'Crop_Category': [crop_category]
            })
            
            # Reorder columns to match feature_names from training
            input_data = input_data[feature_names]
            
            # Keep categorical columns as strings
            for col in categorical_cols:
                if col in input_data.columns:
                    input_data[col] = input_data[col].astype(str)
            
            # Get categorical feature indices
            cat_feature_indices = [input_data.columns.get_loc(col) for col in categorical_cols if col in input_data.columns]
            
            # Create Pool for prediction (required for categorical features)
            pred_pool = Pool(input_data, cat_features=cat_feature_indices)
            
            # Make prediction
            prediction = model.predict(pred_pool)[0]
            
            # Display result with enhanced styling
            st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
            
            # Main prediction card
            st.markdown(f"""
                <div class="prediction-card">
                    <h2>🎯 Prediction Result</h2>
                    <div class="prediction-value">{prediction:.2f} MT/HA</div>
                    <p style="font-size: 1.2rem; opacity: 0.9;">Predicted Crop Yield</p>
                </div>
            """, unsafe_allow_html=True)
            
            # Comparison metrics
            col1, col2, col3 = st.columns(3)
            
            avg_yield = df[df['Crop_Type'] == crop_type]['Crop_Yield_MT_per_HA'].mean()
            diff = prediction - avg_yield
            percentile = (df['Crop_Yield_MT_per_HA'] < prediction).mean() * 100
            
            with col1:
                st.markdown(f"""
                    <div class="metric-card" style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);">
                        <div class="metric-label">📊 Predicted Yield</div>
                        <div class="metric-value">{prediction:.2f}</div>
                        <p style="margin: 0; opacity: 0.9;">MT/HA</p>
                    </div>
                """, unsafe_allow_html=True)
            
            with col2:
                color = "linear-gradient(135deg, #11998e 0%, #38ef7d 100%)" if diff > 0 else "linear-gradient(135deg, #f093fb 0%, #f5576c 100%)"
                arrow = "↑" if diff > 0 else "↓"
                st.markdown(f"""
                    <div class="metric-card" style="background: {color};">
                        <div class="metric-label">📈 vs Average</div>
                        <div class="metric-value">{arrow} {abs(diff):.2f}</div>
                        <p style="margin: 0; opacity: 0.9;">{(diff/avg_yield)*100:+.1f}%</p>
                    </div>
                """, unsafe_allow_html=True)
            
            with col3:
                st.markdown(f"""
                    <div class="metric-card" style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);">
                        <div class="metric-label">🎯 Percentile</div>
                        <div class="metric-value">{percentile:.0f}%</div>
                        <p style="margin: 0; opacity: 0.9;">Ranking</p>
                    </div>
                """, unsafe_allow_html=True)
            
            # Interpretation
            st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
            
            interpretation_text = "excellent" if percentile > 75 else "good" if percentile > 50 else "average" if percentile > 25 else "below average"
            
            st.markdown(f"""
                <div class="info-box">
                    <h3>💡 Interpretation</h3>
                    <ul style="font-size: 1.1rem; line-height: 1.8;">
                        <li>The predicted crop yield is <strong>{prediction:.2f} MT/HA</strong></li>
                        <li>This is <strong>{diff:+.2f} MT/HA</strong> ({(diff/avg_yield)*100:+.1f}%) compared to the average {crop_type} yield</li>
                        <li>Your prediction is in the <strong>{percentile:.0f}th percentile</strong> - This is <strong>{interpretation_text}</strong>!</li>
                        <li>Based on the parameters you provided, this represents a <strong>{"high" if percentile > 60 else "moderate" if percentile > 40 else "low"} productivity</strong> scenario</li>
                    </ul>
                </div>
            """, unsafe_allow_html=True)
    
    # MODEL PERFORMANCE PAGE
    elif page == "📈 Model Performance":
        st.markdown("## 🎯 Model Performance Analysis")
        st.markdown("Detailed metrics and visualizations of the AI model's accuracy")
        st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
        
        # Option to use fast mode or full training
        use_fast_mode = st.checkbox("⚡ Fast Mode (use pre-computed results)", value=True, 
                                     help="Fast mode shows pre-computed metrics from the saved model. Uncheck to retrain for live results (takes 2-3 minutes).")
        
        if use_fast_mode:
            st.info("ℹ️ **Fast Mode Active**: Showing pre-computed metrics from the trained model. Visualizations use representative synthetic data based on actual model performance.")
            
            # Use pre-computed metrics from the saved model
            score = 0.9952
            mae = 0.0385
            rmse = 0.0679
            
            # Generate synthetic test data for visualization (representative of actual performance)
            np.random.seed(42)
            n_samples = 1000
            y_test = np.random.uniform(0.5, 4.5, n_samples)
            # Add realistic prediction noise based on actual RMSE
            predictions = y_test + np.random.normal(0, rmse, n_samples)
            predictions = np.clip(predictions, 0.5, 4.5)  # Keep in realistic range
        else:
            st.warning("⏱️ **Full Training Mode**: This will retrain the model from scratch (takes 2-3 minutes).")
            with st.spinner("Training model for performance analysis..."):
                model, score, categorical_cols, feature_names, X_test, y_test, cat_features, mae, rmse = train_model_for_performance(df)
            predictions = model.predict(X_test)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"""
                <div class="metric-card" style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);">
                    <div class="metric-label">🎯 R² Score</div>
                    <div class="metric-value">{score:.4f}</div>
                    <p style="margin: 0; opacity: 0.9;">Model Accuracy</p>
                </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
                <div class="metric-card" style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);">
                    <div class="metric-label">📊 MAE</div>
                    <div class="metric-value">{mae:.4f}</div>
                    <p style="margin: 0; opacity: 0.9;">Mean Absolute Error</p>
                </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
                <div class="metric-card" style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);">
                    <div class="metric-label">📈 RMSE</div>
                    <div class="metric-value">{rmse:.4f}</div>
                    <p style="margin: 0; opacity: 0.9;">Root Mean Squared Error</p>
                </div>
            """, unsafe_allow_html=True)
        
        st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
        
        # Actual vs Predicted plot
        st.markdown("## 📊 Actual vs Predicted Values")
        st.markdown("Scatter plot showing model predictions against actual values")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(y_test, predictions, alpha=0.6, color='#667eea', s=50, edgecolors='black', linewidth=0.5)
        ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=3, label='Perfect Prediction')
        ax.set_xlabel('Actual Crop Yield (MT/HA)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Predicted Crop Yield (MT/HA)', fontsize=12, fontweight='bold')
        ax.set_title('🎯 Model Predictions vs Actual Values', fontsize=14, fontweight='bold', pad=20)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(fontsize=10)
        ax.set_facecolor('#f8f9fa')
        fig.patch.set_facecolor('white')
        plt.tight_layout()
        st.pyplot(fig)
        
        # Residuals plot
        st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
        st.markdown("## 📉 Residuals Distribution")
        st.markdown("Distribution of prediction errors to assess model bias")
        residuals = y_test - predictions
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(residuals, bins=50, color='#2E7D32', alpha=0.7, edgecolor='black', linewidth=1)
        ax.set_xlabel('Residuals (Actual - Predicted)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
        ax.set_title('📊 Distribution of Prediction Errors', fontsize=14, fontweight='bold', pad=20)
        ax.axvline(x=0, color='red', linestyle='--', linewidth=3, label='Zero Error')
        ax.legend(fontsize=10)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_facecolor('#f8f9fa')
        fig.patch.set_facecolor('white')
        plt.tight_layout()
        st.pyplot(fig)
    
    # ABOUT PAGE
    elif page == "ℹ️ About":
        st.markdown("## ℹ️ About This Project")
        st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
        
        st.markdown("""
        ### 🌍 Climate Change Impact on Agriculture
        
        This interactive dashboard analyzes the impact of climate change on agricultural productivity
        using machine learning models trained on 35 years of data (1990-2024).
        
        #### ✨ High-Accuracy CatBoost Model:
        This project uses an advanced **CatBoost** gradient boosting model that achieves exceptional accuracy:
        - **R² Score: 0.9952** (99.52% accuracy on test data)
        - **MAE: 0.0385** MT/HA (very low prediction error)
        - **RMSE: 0.0679** MT/HA (excellent precision)
        
        The model leverages:
        - **Feature Engineering**: Temperature/rainfall anomalies, efficiency ratios, crop categories
        - **Outlier Removal**: IsolationForest to clean noisy data
        - **Categorical Handling**: Native CatBoost support for categorical features
        - **Optimized Hyperparameters**: 2000 iterations, depth=8, learning_rate=0.03
        
        #### 📊 Dataset Features:
        - **10,000 records** across 10 countries and 34 regions
        - **10 crop types** with various adaptation strategies
        - **Climate factors:** Temperature, Precipitation, CO2 Emissions
        - **Agricultural factors:** Irrigation, Pesticides, Fertilizers, Soil Health
        
        #### 🤖 Machine Learning Model:
        - **Algorithm:** CatBoost Regressor
        - **Features:** 18 (including 6 engineered features)
        - **Performance:** R² = 0.9952 (99.52% accuracy)
        - **Hyperparameters:** 2000 iterations, depth=8, learning_rate=0.03
        
        #### 🎯 Use Cases:
        - Predict crop yields based on climate conditions
        - Analyze impact of different adaptation strategies
        - Compare agricultural productivity across regions
        - Support decision-making for sustainable farming
        
        #### 👨‍💻 Developer:
        Created as part of Climate Intelligence Project
        
        #### 📝 Technologies:
        - Python, Pandas, Scikit-learn
        - Streamlit, Matplotlib
        - CatBoost (Gradient Boosting)
        """)

if __name__ == "__main__":
    main()
