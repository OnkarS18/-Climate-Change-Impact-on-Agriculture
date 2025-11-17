# 🌾 Climate Change Impact on Agriculture - AI Prediction Dashboard

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-red)](https://streamlit.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2%2B-green)](https://catboost.ai/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An interactive machine learning dashboard that predicts crop yields based on climate and agricultural factors using a high-accuracy CatBoost model (99.52% accuracy).

![Dashboard Preview](https://img.shields.io/badge/Status-Production%20Ready-brightgreen)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Model Performance](#model-performance)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Usage Guide](#usage-guide)
- [Model Details](#model-details)
- [Dataset Information](#dataset-information)
- [Deployment](#deployment)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

---

## 🎯 Overview

This project analyzes the impact of climate change on agricultural productivity using machine learning. It provides:

- **AI-Powered Predictions**: Predict crop yields based on 20 environmental and agricultural factors
- **Interactive Dashboard**: Beautiful Streamlit interface with real-time visualizations
- **High Accuracy**: 99.52% accuracy (R² = 0.9952) using CatBoost gradient boosting
- **35 Years of Data**: Analysis of climate data from 1990-2024 across 10 countries

### Key Highlights

- 🎯 **99.52% Accuracy** - State-of-the-art CatBoost model
- ⚡ **Instant Predictions** - Pre-trained model loads in <1 second
- 📊 **10,000+ Records** - Comprehensive agricultural dataset
- 🌍 **10 Countries** - Global climate impact analysis
- 🌾 **5 Crop Types** - Wheat, Corn, Rice, Coffee, Sugarcane

---

## ✨ Features

### 🏠 Home Page

- Dataset overview and key statistics
- Quick insights with interactive visualizations
- Average yield by crop type and country

### 📊 Data Explorer

- Filter data by country, crop type, and year range
- View and download filtered datasets
- Statistical summaries and analysis

### 🤖 Prediction Engine

- Interactive input form with 13 parameters
- Real-time crop yield predictions
- Comparison with historical averages
- Percentile ranking

### 📈 Model Performance

- Detailed accuracy metrics (R², MAE, RMSE)
- Actual vs Predicted scatter plots
- Residuals distribution analysis
- Fast Mode for instant results

### ℹ️ About

- Project documentation
- Model architecture details
- Technology stack information

---

## 🎯 Model Performance

Our CatBoost model achieves exceptional accuracy:

| Metric              | Value        | Description               |
| ------------------- | ------------ | ------------------------- |
| **R² Score**        | 0.9952       | 99.52% variance explained |
| **MAE**             | 0.0385 MT/HA | Mean Absolute Error       |
| **RMSE**            | 0.0679 MT/HA | Root Mean Squared Error   |
| **Training Time**   | ~2 minutes   | On standard hardware      |
| **Prediction Time** | <1ms         | Per sample                |

### Model Comparison

| Model               | R² Score   | MAE        | RMSE       |
| ------------------- | ---------- | ---------- | ---------- |
| **CatBoost (Ours)** | **0.9952** | **0.0385** | **0.0679** |
| Random Forest       | 0.95-0.96  | ~0.10      | ~0.15      |
| XGBoost             | 0.94-0.95  | ~0.12      | ~0.18      |
| Linear Regression   | 0.60-0.70  | ~0.40      | ~0.50      |

---

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- 2GB free disk space
- Internet connection (for initial setup)

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/climate-agriculture-ai.git
cd climate-agriculture-ai
```

### Step 2: Create Virtual Environment (Recommended)

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS/Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

**Dependencies:**

- streamlit>=1.28.0
- pandas>=2.0.0
- numpy>=1.24.0
- matplotlib>=3.7.0
- scikit-learn>=1.3.0
- catboost>=1.2.0

### Step 4: Verify Installation

```bash
python test_catboost_app.py
```

Expected output:

```
✅ ALL TESTS PASSED!
🚀 Your CatBoost model is ready for the Streamlit app!
```

---

## ⚡ Quick Start

### Option 1: Run with Pre-trained Model (Recommended)

The model is already trained and ready to use!

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

### Option 2: Retrain Model (Optional)

If you want to retrain the model from scratch:

```bash
python train_catboost_model.py
```

This will:

- Load and clean the dataset
- Engineer features
- Train CatBoost model (takes ~2 minutes)
- Save model as `best_cleaned_catboost_model.cbm`

Then run the app:

```bash
streamlit run app.py
```

---

## 📁 Project Structure

```
climate-agriculture-ai/
│
├── app.py                                      # Main Streamlit application
├── train_catboost_model.py                     # Model training script
├── test_catboost_app.py                        # Model testing script
│
├── best_cleaned_catboost_model.cbm             # Pre-trained model (8.4 MB)
├── climate_change_impact_on_agriculture_2024.csv  # Dataset (10,000 records)
│
├── requirements.txt                            # Python dependencies
├── .gitignore                                  # Git ignore rules
├── README.md                                   # This file
│
└── .venv/                                      # Virtual environment (not in git)
```

---

## 📖 Usage Guide

### Making Predictions

1. **Launch the App**

   ```bash
   streamlit run app.py
   ```

2. **Navigate to Prediction Page**

   - Click "🤖 Prediction" in the sidebar

3. **Enter Parameters**

   - **Location**: Select country, region
   - **Crop**: Choose crop type
   - **Climate**: Set temperature, precipitation, CO2 levels
   - **Agriculture**: Adjust irrigation, fertilizer, pesticide usage
   - **Soil**: Set soil health index

4. **Get Prediction**
   - Click "🔮 Predict Crop Yield"
   - View predicted yield in MT/HA
   - Compare with historical averages
   - See percentile ranking

### Exploring Data

1. **Navigate to Data Explorer**

   - Click "📊 Data Explorer" in sidebar

2. **Apply Filters**

   - Select countries
   - Choose crop types
   - Set year range

3. **Analyze Results**
   - View filtered data table
   - Check statistical summaries
   - Download filtered dataset

### Viewing Model Performance

1. **Navigate to Model Performance**

   - Click "📈 Model Performance" in sidebar

2. **Choose Mode**

   - **Fast Mode** (default): Instant results with pre-computed metrics
   - **Full Training Mode**: Retrain model for live results (takes 2-3 minutes)

3. **Analyze Metrics**
   - View R², MAE, RMSE
   - Examine Actual vs Predicted plot
   - Check Residuals distribution

---

## 🤖 Model Details

### Algorithm: CatBoost Regressor

CatBoost (Categorical Boosting) is a gradient boosting algorithm that:

- Handles categorical features natively
- Reduces overfitting through ordered boosting
- Provides fast training and prediction
- Achieves state-of-the-art accuracy

### Hyperparameters

```python
CatBoostRegressor(
    iterations=2000,        # Number of boosting iterations
    depth=8,                # Tree depth
    learning_rate=0.03,     # Learning rate
    loss_function="RMSE",   # Root Mean Squared Error
    l2_leaf_reg=3,          # L2 regularization
    random_seed=42          # For reproducibility
)
```

### Features (20 Total)

#### Original Features (13)

1. Year
2. Country (categorical)
3. Region (categorical)
4. Crop_Type (categorical)
5. Average_Temperature_C
6. Total_Precipitation_mm
7. CO2_Emissions_MT
8. Extreme_Weather_Events
9. Irrigation*Access*%
10. Pesticide_Use_KG_per_HA
11. Fertilizer_Use_KG_per_HA
12. Soil_Health_Index
13. Adaptation_Strategies (categorical)
14. Economic_Impact_Million_USD

#### Engineered Features (6)

15. **Temp_Anomaly**: Temperature deviation from regional mean
16. **Rain_Anomaly**: Precipitation deviation from regional mean
17. **CO2_per_Temp**: CO2 emissions normalized by temperature
18. **Fertilizer_Efficiency**: Yield per unit of fertilizer
19. **Pesticide_Efficiency**: Yield per unit of pesticide
20. **Crop_Category**: Grouped crop types (Grain, Plantation, CashCrop)

### Data Preprocessing

1. **Data Cleaning**

   - Remove duplicates
   - Drop rows with negative values
   - Handle missing values

2. **Outlier Removal**

   - Method: IsolationForest
   - Contamination: 3%
   - Result: 8,550 clean records from 10,000

3. **Feature Engineering**

   - Calculate regional anomalies
   - Compute efficiency ratios
   - Group crop categories

4. **Categorical Handling**
   - Convert to string type
   - CatBoost handles internally (no one-hot encoding needed)

---

## 📊 Dataset Information

### Overview

- **Source**: Climate Change Impact on Agriculture 2024
- **Records**: 10,000 observations
- **Time Period**: 1990-2024 (35 years)
- **Countries**: 10 (USA, India, China, Brazil, etc.)
- **Regions**: 34 diverse geographical areas
- **Crop Types**: 5 (Wheat, Corn, Rice, Coffee, Sugarcane)

### Key Statistics

| Attribute                           | Value                           |
| ----------------------------------- | ------------------------------- |
| Total Records                       | 10,000                          |
| Clean Records (after preprocessing) | 8,550                           |
| Countries                           | 10                              |
| Regions                             | 34                              |
| Crop Types                          | 5                               |
| Years Covered                       | 35 (1990-2024)                  |
| Features                            | 20 (14 original + 6 engineered) |

### Data Distribution

- **Temperature Range**: -5°C to 35°C
- **Precipitation Range**: 200mm to 3000mm
- **Crop Yield Range**: 0.5 to 4.5 MT/HA
- **Average Yield**: ~2.27 MT/HA

---

## 🌐 Deployment

### Deploy to Streamlit Cloud (Recommended)

1. **Push to GitHub**

   ```bash
   git add .
   git commit -m "Ready for deployment"
   git push origin main
   ```

2. **Deploy on Streamlit Cloud**

   - Go to [share.streamlit.io](https://share.streamlit.io)
   - Click "New app"
   - Select your repository
   - Set main file: `app.py`
   - Click "Deploy"

3. **Configuration**
   - Streamlit Cloud will automatically install dependencies from `requirements.txt`
   - Model file (`best_cleaned_catboost_model.cbm`) will be included
   - App will be live in 5-10 minutes

### Deploy with Docker

1. **Create Dockerfile**

   ```dockerfile
   FROM python:3.9-slim

   WORKDIR /app

   COPY requirements.txt .
   RUN pip install -r requirements.txt

   COPY . .

   EXPOSE 8501

   CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
   ```

2. **Build and Run**
   ```bash
   docker build -t climate-agriculture-app .
   docker run -p 8501:8501 climate-agriculture-app
   ```

### Local Network Deployment

Run the app and access from other devices on your network:

```bash
streamlit run app.py --server.address=0.0.0.0
```

Access from other devices using your computer's IP address:

```
http://YOUR_IP_ADDRESS:8501
```

---

## 🔧 Troubleshooting

### Common Issues

#### Issue 1: Model file not found

**Error**: `Model file not found! Please run: python train_catboost_model.py`

**Solution**:

```bash
python train_catboost_model.py
```

#### Issue 2: Import errors

**Error**: `ModuleNotFoundError: No module named 'catboost'`

**Solution**:

```bash
pip install -r requirements.txt
```

#### Issue 3: Port already in use

**Error**: `Address already in use`

**Solution**:

```bash
streamlit run app.py --server.port=8502
```

#### Issue 4: Slow loading

**Problem**: Model Performance page takes long to load

**Solution**: Ensure "Fast Mode" checkbox is enabled (default)

### Performance Tips

1. **Use Fast Mode**: Enable Fast Mode on Model Performance page for instant results
2. **Close Unused Tabs**: Close other browser tabs to free memory
3. **Clear Cache**: If app behaves strangely, clear Streamlit cache:
   - Press `C` in the app
   - Or restart the app

### Getting Help

- **GitHub Issues**: [Report a bug](https://github.com/yourusername/climate-agriculture-ai/issues)
- **Documentation**: Check this README
- **Streamlit Docs**: [streamlit.io/docs](https://docs.streamlit.io/)
- **CatBoost Docs**: [catboost.ai/docs](https://catboost.ai/docs/)

---

## 🤝 Contributing

Contributions are welcome! Here's how you can help:

### Reporting Bugs

1. Check if the bug is already reported in [Issues](https://github.com/yourusername/climate-agriculture-ai/issues)
2. If not, create a new issue with:
   - Clear description
   - Steps to reproduce
   - Expected vs actual behavior
   - Screenshots (if applicable)

### Suggesting Features

1. Open an issue with the `enhancement` label
2. Describe the feature and its benefits
3. Provide examples or mockups if possible

### Pull Requests

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **Dataset**: Climate Change Impact on Agriculture 2024
- **CatBoost**: Yandex for the excellent gradient boosting library
- **Streamlit**: For the amazing web app framework
- **Contributors**: Thanks to all who have contributed to this project

---

## 📞 Contact

**Project Maintainer**: Your Name

- GitHub: [@yourusername](https://github.com/yourusername)
- Email: your.email@example.com
- LinkedIn: [Your LinkedIn](https://linkedin.com/in/yourprofile)

---

## 🌟 Star History

If you find this project useful, please consider giving it a star ⭐

---

## 📈 Project Stats

![GitHub stars](https://img.shields.io/github/stars/yourusername/climate-agriculture-ai?style=social)
![GitHub forks](https://img.shields.io/github/forks/yourusername/climate-agriculture-ai?style=social)
![GitHub watchers](https://img.shields.io/github/watchers/yourusername/climate-agriculture-ai?style=social)

---

**Built with ❤️ using Python, CatBoost, and Streamlit**

**Last Updated**: November 2025
