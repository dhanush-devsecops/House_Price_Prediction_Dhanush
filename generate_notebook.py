import nbformat as nbf
import os

# Create a new notebook
nb = nbf.v4.new_notebook()

cells = []

# Title & Overview
cells.append(nbf.v4.new_markdown_cell("""# House Price Prediction & Analysis
**Author:** Dhanush
**Date:** June 19, 2026

### Overview
This notebook presents an end-to-end data science pipeline for predicting house prices. It covers:
1. **Exploratory Data Analysis (EDA)**: Understanding the data distribution and relationships.
2. **Data Preprocessing**: Handling categorical variables and feature scaling.
3. **Machine Learning Modeling**: Training and comparing Linear Regression and Random Forest models.
4. **Automated PDF Reporting**: Generating a professional summary report (`summary.pdf`) containing the model performance metrics and key charts.
"""))

# Imports
cells.append(nbf.v4.new_code_cell("""import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn import metrics
import subprocess
from datetime import datetime

# Configure visualization settings
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['font.family'] = 'sans-serif'
"""))

# Section 1: Data Import
cells.append(nbf.v4.new_markdown_cell("""## 1. Load and Inspect the Dataset
We load the `Housing.csv` dataset and inspect its structure, dimensions, and statistical properties.
"""))

cells.append(nbf.v4.new_code_cell("""# Load the dataset
df = pd.read_csv('Housing.csv')
print(f"Dataset Dimensions: {df.shape[0]} rows, {df.shape[1]} columns")
df.head()
"""))

cells.append(nbf.v4.new_code_cell("""# Check column types and missing values
df.info()
"""))

cells.append(nbf.v4.new_code_cell("""# Summary statistics of numerical features
df.describe()
"""))

# Section 2: EDA
cells.append(nbf.v4.new_markdown_cell("""## 2. Exploratory Data Analysis & Visualizations
We generate visualizations to understand the target variable distribution and the linear correlations between features.
"""))

cells.append(nbf.v4.new_code_cell("""# Create charts directory if it doesn't exist
os.makedirs('charts', exist_ok=True)

# 1. House Price Distribution Plot
plt.figure(figsize=(10, 6))
sns.histplot(df['price'], kde=True, color='#2563eb', bins=30, edgecolor='white', alpha=0.8)
plt.title('Distribution of House Prices', fontsize=16, fontweight='bold', pad=15, color='#1e3a8a')
plt.xlabel('Price (in INR)', fontsize=12, labelpad=10)
plt.ylabel('Count / Frequency', fontsize=12, labelpad=10)

# Format the x-axis to display regular currency formatting
plt.gca().xaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: "{:,}".format(int(x))))
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig('charts/house_price_distribution.png', dpi=300)
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""### Feature Encoding & Preprocessing
To analyze correlation across all features (including categorical ones) and train models, we encode:
- Yes/No binary values to `1`/`0`
- Furnishing status (`furnished`, `semi-furnished`, `unfurnished`) to one-hot columns.
"""))

cells.append(nbf.v4.new_code_cell("""# Preprocess data
df_encoded = df.copy()

# List of binary columns to map
binary_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea']
for col in binary_cols:
    df_encoded[col] = df_encoded[col].map({'yes': 1, 'no': 0})

# One-hot encode furnishingstatus
df_encoded = pd.get_dummies(df_encoded, columns=['furnishingstatus'], drop_first=True)

# Check the preprocessed dataset
df_encoded.head()
"""))

cells.append(nbf.v4.new_code_cell("""# 2. Correlation Heatmap
plt.figure(figsize=(12, 10))
corr = df_encoded.corr()

# Mask the upper triangle for visual clarity
mask = np.triu(np.ones_like(corr, dtype=bool))
cmap = sns.diverging_palette(240, 10, as_cmap=True)

sns.heatmap(corr, mask=mask, cmap=cmap, vmax=.8, center=0,
            square=True, linewidths=.5, cbar_kws={"shrink": .7}, annot=True, fmt=".2f", annot_kws={"size": 9})

plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold', pad=15, color='#1e3a8a')
plt.tight_layout()
plt.savefig('charts/correlation_heatmap.png', dpi=300)
plt.show()
"""))

# Section 3: Modeling
cells.append(nbf.v4.new_markdown_cell("""## 3. Model Building & Evaluation
We split our dataset into training and testing sets, scale the features, and compare a **Multiple Linear Regression** model with a **Random Forest Regressor**.
"""))

cells.append(nbf.v4.new_code_cell("""# Separate features and target
X = df_encoded.drop('price', axis=1)
y = df_encoded['price']

# Train-Test Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training features shape: {X_train.shape}")
print(f"Testing features shape: {X_test.shape}")
"""))

cells.append(nbf.v4.new_code_cell("""# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
"""))

cells.append(nbf.v4.new_markdown_cell("""### Model 1: Multiple Linear Regression"""))

cells.append(nbf.v4.new_code_cell("""# Train Linear Regression model
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)

# Predict on test set
y_pred_lr = lr_model.predict(X_test_scaled)

# Evaluation metrics
r2_lr = metrics.r2_score(y_test, y_pred_lr)
mae_lr = metrics.mean_absolute_error(y_test, y_pred_lr)
mse_lr = metrics.mean_squared_error(y_test, y_pred_lr)
rmse_lr = np.sqrt(mse_lr)

print("Multiple Linear Regression Performance:")
print(f"R-squared: {r2_lr:.4f}")
print(f"MAE: {mae_lr:,.2f} INR")
print(f"RMSE: {rmse_lr:,.2f} INR")
"""))

cells.append(nbf.v4.new_markdown_cell("""### Model 2: Random Forest Regressor"""))

cells.append(nbf.v4.new_code_cell("""# Train Random Forest Regressor
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train_scaled, y_train)

# Predict on test set
y_pred_rf = rf_model.predict(X_test_scaled)

# Evaluation metrics
r2_rf = metrics.r2_score(y_test, y_pred_rf)
mae_rf = metrics.mean_absolute_error(y_test, y_pred_rf)
mse_rf = metrics.mean_squared_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mse_rf)

print("Random Forest Regressor Performance:")
print(f"R-squared: {r2_rf:.4f}")
print(f"MAE: {mae_rf:,.2f} INR")
print(f"RMSE: {rmse_rf:,.2f} INR")
"""))

cells.append(nbf.v4.new_markdown_cell("""### Model Selection & Verification Plot"""))

cells.append(nbf.v4.new_code_cell("""# Determine the best performing model
best_model_name = "Linear Regression" if r2_lr > r2_rf else "Random Forest"
y_pred_best = y_pred_lr if r2_lr > r2_rf else y_pred_rf
best_r2 = max(r2_lr, r2_rf)
best_mae = mae_lr if r2_lr > r2_rf else mae_rf
best_rmse = rmse_lr if r2_lr > r2_rf else rmse_rf

print(f"Best Performing Model on Test Set: {best_model_name} (R-squared = {best_r2:.4f})")

# Save predictions for visualization
plt.figure(figsize=(10, 6))
sns.scatterplot(x=y_test, y=y_pred_best, alpha=0.7, color='#10b981', edgecolor='w', s=60)

# 45-degree reference line
max_val = max(y_test.max(), y_pred_best.max())
min_val = min(y_test.min(), y_pred_best.min())
plt.plot([min_val, max_val], [min_val, max_val], color='#ef4444', linestyle='--', lw=2, label='Perfect Prediction')

plt.title(f'Actual vs Predicted House Prices ({best_model_name})', fontsize=16, fontweight='bold', pad=15, color='#1e3a8a')
plt.xlabel('Actual Price (in INR)', fontsize=12)
plt.ylabel('Predicted Price (in INR)', fontsize=12)

# Format ticks
plt.gca().xaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: "{:,}".format(int(x))))
plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: "{:,}".format(int(x))))
plt.xticks(rotation=30)
plt.legend(loc='upper left')
plt.tight_layout()
plt.savefig('charts/actual_vs_predicted.png', dpi=300)
plt.show()
"""))

# Section 4: Report Generation
cells.append(nbf.v4.new_markdown_cell("""## 4. Automated PDF Report Generation
We assemble our results, statistics, and visualizations into an HTML report and convert it to a print-ready PDF using headless LibreOffice.
"""))

cells.append(nbf.v4.new_code_cell("""# Get absolute paths of images for reliable PDF compilation
img_dist = os.path.abspath('charts/house_price_distribution.png')
img_corr = os.path.abspath('charts/correlation_heatmap.png')
img_pred = os.path.abspath('charts/actual_vs_predicted.png')

html_content = f'''<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>House Price Prediction Summary Report</title>
<style>
    @page {{
        size: A4;
        margin: 1.5cm;
    }}
    body {{
        font-family: Arial, Helvetica, sans-serif;
        color: #1e293b;
        background-color: #ffffff;
        line-height: 1.5;
        margin: 0;
        padding: 0;
    }}
</style>
</head>
<body>

    <!-- PAGE 1: TITLE & EXECUTIVE SUMMARY -->
    <table style="width: 100%; background-color: #1e3a8a; color: white; border-collapse: collapse; margin-bottom: 25px;">
        <tr>
            <td style="padding: 25px; vertical-align: middle;">
                <div style="font-size: 26px; font-weight: bold; color: white;">House Price Prediction Report</div>
                <div style="font-size: 13px; color: #93c5fd; margin-top: 4px;">Data Science Case Study | Delhi Region Dataset</div>
            </td>
            <td style="padding: 25px; text-align: right; font-size: 12px; color: #93c5fd; vertical-align: middle; line-height: 1.4;">
                <strong>Author:</strong> Dhanush<br>
                <strong>Date:</strong> {datetime.now().strftime("%B %d, %Y")}<br>
                <strong>Model Type:</strong> Supervised Learning
            </td>
        </tr>
    </table>
    
    <div style="color: #1e3a8a; font-size: 20px; font-weight: bold; border-bottom: 2px solid #cbd5e1; padding-bottom: 6px; margin-top: 10px; margin-bottom: 12px;">Executive Summary</div>
    
    <div style="background-color: #eff6ff; border-left: 4px solid #2563eb; padding: 12px 15px; border-radius: 0 6px 6px 0; margin-bottom: 25px; font-size: 13.5px; line-height: 1.6;">
        This study constructs and evaluates predictive models using a housing dataset from the Delhi region (545 observations, 13 features). The main goal is to accurately forecast housing values and understand the primary structural factors affecting prices. Two regression models were trained: Multiple Linear Regression and Random Forest Regressor. The selected model is <strong>{best_model_name}</strong>, which explains <strong>{best_r2*100:.1f}%</strong> of the variance in test dataset prices.
    </div>
    
    <!-- KPI CARDS TABLE -->
    <table style="width: 100%; border-collapse: collapse; margin-bottom: 25px;">
        <tr>
            <td style="width: 32%; background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 15px; text-align: center; vertical-align: middle;">
                <div style="font-size: 22px; font-weight: bold; color: #1e3a8a; margin-bottom: 4px;">545</div>
                <div style="font-size: 10px; color: #64748b; text-transform: uppercase; letter-spacing: 0.5px; font-weight: bold;">Dataset Records</div>
            </td>
            <td style="width: 2%;"></td>
            <td style="width: 32%; background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 15px; text-align: center; vertical-align: middle;">
                <div style="font-size: 18px; font-weight: bold; color: #2563eb; margin-bottom: 4px;">{best_model_name}</div>
                <div style="font-size: 10px; color: #64748b; text-transform: uppercase; letter-spacing: 0.5px; font-weight: bold;">Selected Model</div>
            </td>
            <td style="width: 2%;"></td>
            <td style="width: 32%; background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 15px; text-align: center; vertical-align: middle;">
                <div style="font-size: 22px; font-weight: bold; color: #10b981; margin-bottom: 4px;">{best_r2:.4f}</div>
                <div style="font-size: 10px; color: #64748b; text-transform: uppercase; letter-spacing: 0.5px; font-weight: bold;">Test R&sup2; Score</div>
            </td>
        </tr>
    </table>
    
    <div style="color: #1e3a8a; font-size: 20px; font-weight: bold; border-bottom: 2px solid #cbd5e1; padding-bottom: 6px; margin-top: 25px; margin-bottom: 12px;">Model Performance Evaluation</div>
    <p style="font-size: 13px; margin-bottom: 12px;">The models were trained on 80% of the dataset and evaluated on the remaining 20% test partition:</p>
    
    <table style="width: 100%; border-collapse: collapse; margin-bottom: 25px;">
        <thead>
            <tr>
                <th style="background-color: #f1f5f9; color: #1e293b; font-weight: bold; text-align: left; padding: 10px 12px; border-bottom: 2px solid #94a3b8; font-size: 13px;">Model Name</th>
                <th style="background-color: #f1f5f9; color: #1e293b; font-weight: bold; text-align: left; padding: 10px 12px; border-bottom: 2px solid #94a3b8; font-size: 13px;">R&sup2; Score</th>
                <th style="background-color: #f1f5f9; color: #1e293b; font-weight: bold; text-align: left; padding: 10px 12px; border-bottom: 2px solid #94a3b8; font-size: 13px;">Mean Absolute Error (MAE)</th>
                <th style="background-color: #f1f5f9; color: #1e293b; font-weight: bold; text-align: left; padding: 10px 12px; border-bottom: 2px solid #94a3b8; font-size: 13px;">Root Mean Squared Error (RMSE)</th>
            </tr>
        </thead>
        <tbody>
            <tr style="background-color: {'#f0fdf4' if best_model_name == 'Linear Regression' else '#ffffff'};">
                <td style="padding: 10px 12px; border-bottom: 1px solid #e2e8f0; font-size: 13px;">Multiple Linear Regression</td>
                <td style="padding: 10px 12px; border-bottom: 1px solid #e2e8f0; font-size: 13px;"><strong>{r2_lr:.4f}</strong></td>
                <td style="padding: 10px 12px; border-bottom: 1px solid #e2e8f0; font-size: 13px;">INR {mae_lr:,.2f}</td>
                <td style="padding: 10px 12px; border-bottom: 1px solid #e2e8f0; font-size: 13px;">INR {rmse_lr:,.2f}</td>
            </tr>
            <tr style="background-color: {'#f0fdf4' if best_model_name == 'Random Forest' else '#ffffff'};">
                <td style="padding: 10px 12px; border-bottom: 1px solid #e2e8f0; font-size: 13px;">Random Forest Regressor</td>
                <td style="padding: 10px 12px; border-bottom: 1px solid #e2e8f0; font-size: 13px;"><strong>{r2_rf:.4f}</strong></td>
                <td style="padding: 10px 12px; border-bottom: 1px solid #e2e8f0; font-size: 13px;">INR {mae_rf:,.2f}</td>
                <td style="padding: 10px 12px; border-bottom: 1px solid #e2e8f0; font-size: 13px;">INR {rmse_rf:,.2f}</td>
            </tr>
        </tbody>
    </table>
    
    <table style="width: 100%; border-top: 1px solid #e2e8f0; margin-top: 30px;">
        <tr>
            <td style="padding-top: 10px; text-align: center; font-size: 10px; color: #94a3b8;">
                House Price Prediction Summary Report &bull; Dhanush &bull; Page 1 of 3
            </td>
        </tr>
    </table>
    
    <!-- PAGE 2: EXPLORATORY DATA ANALYSIS -->
    <h2 style="page-break-before: always; color: #1e3a8a; font-size: 20px; font-weight: bold; border-bottom: 2px solid #cbd5e1; padding-bottom: 6px; margin-top: 0; margin-bottom: 12px;">Exploratory Data Analysis (EDA)</h2>
    <p style="font-size: 13.5px; line-height: 1.5; margin-bottom: 20px;">
        Prior to training the models, exploratory visualizations were constructed to analyze target variable distribution and examine numerical and encoded correlations.
    </p>
    
    <table style="width: 100%; border-collapse: collapse; border: none; margin-top: 10px;">
        <tr>
            <td style="width: 48%; padding: 5px; text-align: center; vertical-align: top; border: none;">
                <img src="{img_dist}" style="width: 100%; max-width: 360px; border: 1px solid #cbd5e1; border-radius: 6px;">
                <div style="font-size: 11px; color: #64748b; font-style: italic; margin-top: 8px; line-height: 1.3; text-align: left;">
                    <strong>Figure 1: Distribution of House Prices.</strong> Prices show a right-skewed distribution, peaking in the 3M to 5M INR range.
                </div>
            </td>
            <td style="width: 4%;"></td>
            <td style="width: 48%; padding: 5px; text-align: center; vertical-align: top; border: none;">
                <img src="{img_corr}" style="width: 100%; max-width: 360px; border: 1px solid #cbd5e1; border-radius: 6px;">
                <div style="font-size: 11px; color: #64748b; font-style: italic; margin-top: 8px; line-height: 1.3; text-align: left;">
                    <strong>Figure 2: Correlation Heatmap.</strong> Features such as area, bathrooms, air conditioning, and stories display the strongest positive relationships.
                </div>
            </td>
        </tr>
    </table>
    
    <table style="width: 100%; border-top: 1px solid #e2e8f0; margin-top: 60px;">
        <tr>
            <td style="padding-top: 10px; text-align: center; font-size: 10px; color: #94a3b8;">
                House Price Prediction Summary Report &bull; Dhanush &bull; Page 2 of 3
            </td>
        </tr>
    </table>
    
    <!-- PAGE 3: MODEL PREDICTIONS & FINDINGS -->
    <h2 style="page-break-before: always; color: #1e3a8a; font-size: 20px; font-weight: bold; border-bottom: 2px solid #cbd5e1; padding-bottom: 6px; margin-top: 0; margin-bottom: 12px;">Model Predictions & Key Findings</h2>
    <p style="font-size: 13.5px; line-height: 1.5; margin-bottom: 20px;">
        The graph below compares actual prices on the test set against predictions made by the selected model ({best_model_name}).
    </p>
    
    <table style="width: 100%; border-collapse: collapse; border: none; margin-top: 10px;">
        <tr>
            <td style="width: 52%; padding: 5px; text-align: center; vertical-align: middle; border: none;">
                <img src="{img_pred}" style="width: 100%; max-width: 380px; border: 1px solid #cbd5e1; border-radius: 6px;">
                <div style="font-size: 11px; color: #64748b; font-style: italic; margin-top: 8px; line-height: 1.3; text-align: left;">
                    <strong>Figure 3: Predicted vs Actual House Prices.</strong> The red dashed line denotes a perfect 1-to-1 match.
                </div>
            </td>
            <td style="width: 4%;"></td>
            <td style="width: 44%; padding: 10px; vertical-align: top; border: none; background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px;">
                <div style="font-size: 14px; font-weight: bold; color: #1e3a8a; margin-bottom: 10px;">Key Findings & Insights</div>
                
                <div style="margin-bottom: 10px; font-size: 12px; line-height: 1.4;">
                    <strong>1. Area Impact:</strong> The total plot area (`area`) represents the strongest baseline scaling factor for housing valuation.
                </div>
                
                <div style="margin-bottom: 10px; font-size: 12px; line-height: 1.4;">
                    <strong>2. Value Amenities:</strong> Having air conditioning (`airconditioning`) and bathrooms provides the largest value lift.
                </div>
                
                <div style="margin-bottom: 10px; font-size: 12px; line-height: 1.4;">
                    <strong>3. Location Premium:</strong> Preferred neighborhoods (`prefarea`) increase property values significantly.
                </div>
                
                <div style="margin-bottom: 10px; font-size: 12px; line-height: 1.4;">
                    <strong>4. Furnishing Delta:</strong> Unfurnished properties show lower listing averages; staging can help raise sales returns.
                </div>
            </td>
        </tr>
    </table>
    
    <table style="width: 100%; border-top: 1px solid #e2e8f0; margin-top: 40px;">
        <tr>
            <td style="padding-top: 10px; text-align: center; font-size: 10px; color: #94a3b8;">
                House Price Prediction Summary Report &bull; Dhanush &bull; Page 3 of 3
            </td>
        </tr>
    </table>
    
</body>
</html>
'''

# Write html
with open('summary.html', 'w') as f:
    f.write(html_content)

# Convert to PDF
try:
    print("Executing LibreOffice command to convert HTML to PDF...")
    result = subprocess.run([
        '/usr/bin/libreoffice', '--headless', '--convert-to', 'pdf', 'summary.html'
    ], capture_output=True, text=True, check=True)
    print("LibreOffice Output:", result.stdout)
    if os.path.exists('summary.pdf'):
        print("Success: summary.pdf was generated!")
        os.remove('summary.html')
    else:
        print("Error: summary.pdf was not found.")
except Exception as e:
    print("Failed PDF conversion:", e)
"""))

# Assign cells to notebook and save
nb['cells'] = cells

with open('analysis.ipynb', 'w') as f:
    nbf.write(nb, f)

print("Notebook 'analysis.ipynb' successfully generated!")
