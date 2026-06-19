# House Price Prediction & Analysis Pipeline

This project builds a professional-grade machine learning pipeline for predicting house prices using the Delhi region housing dataset. The repository contains a complete Jupyter Notebook covering data preprocessing, exploratory data analysis, regression modeling, and automated generation of a publication-quality PDF summary report.

## Project Structure

```
HousePricePrediction_Dhanush/
├── Housing.csv               # Delhi region housing dataset (545 rows, 13 features)
├── analysis.ipynb            # Core Jupyter notebook containing the full ML pipeline
├── summary.pdf               # Headless LibreOffice compiled executive PDF report
└── charts/                   # Directory containing generated visualization plots
    ├── house_price_distribution.png
    ├── correlation_heatmap.png
    └── actual_vs_predicted.png
```

## Dataset Description

The dataset (`Housing.csv`) comprises **545 observations** of residential properties with **13 columns**:
*   `price`: Sale price of the house (Target variable in INR)
*   `area`: Total plot area of the house (in square feet)
*   `bedrooms`: Number of bedrooms
*   `bathrooms`: Number of bathrooms
*   `stories`: Number of stories/floors
*   `mainroad`: Whether the property is connected to the main road (yes/no)
*   `guestroom`: Whether the property has a guest room (yes/no)
*   `basement`: Whether the property has a basement (yes/no)
*   `hotwaterheating`: Whether the property has hot water heating (yes/no)
*   `airconditioning`: Whether the property has central air conditioning (yes/no)
*   `parking`: Number of parking spaces
*   `prefarea`: Whether the property is located in a preferred neighborhood (yes/no)
*   `furnishingstatus`: Furnishing status of the property (furnished / semi-furnished / unfurnished)

## Machine Learning Pipeline

### 1. Data Preprocessing
*   **Binary Mapping:** Binary variables with `yes`/`no` values are mapped to `1`/`0`.
*   **One-Hot Encoding:** Categorical furnishing status is one-hot encoded into `furnishingstatus_semi-furnished` and `furnishingstatus_unfurnished` variables.
*   **Standard Scaling:** Numeric features are standardized using `StandardScaler` to ensure zero mean and unit variance for stable model convergence.

### 2. Exploratory Data Analysis & Charts
*   **Price Distribution (`charts/house_price_distribution.png`):** Visualizes the right-skewed distribution of housing values, highlighting a high density between 3M and 5M INR.
*   **Correlation Heatmap (`charts/correlation_heatmap.png`):** Details pairwise correlations between all numerical and encoded features, showing that plot size (`area`), bathrooms, and air conditioning have the highest positive correlations with price.

### 3. Model Building & Evaluation
We split the data into **80% training** and **20% testing** partitions and train two regression estimators:
*   **Multiple Linear Regression**
*   **Random Forest Regressor** (100 estimators)

#### Model Performance Metrics on Test Set:

| Model Name | $R^2$ Score | Mean Absolute Error (MAE) | Root Mean Squared Error (RMSE) |
| :--- | :---: | :---: | :---: |
| **Multiple Linear Regression** | **0.6529** | **INR 970,043.40** | **INR 1,324,506.96** |
| Random Forest Regressor | 0.6118 | INR 1,022,197.21 | INR 1,400,694.07 |

*Note: Multiple Linear Regression outperformed Random Forest on this dataset with an $R^2$ of **0.6529**, explaining **65.3%** of the variance in test prices.*

### 4. Verification & Prediction Visuals
*   **Actual vs. Predicted (`charts/actual_vs_predicted.png`):** Compares actual values against model predictions. A 45-degree reference line is plotted to verify prediction boundaries.

### 5. Automated PDF Summary Report
The pipeline automatically compiles a professional, 3-page print-ready executive summary report (`summary.pdf`) containing:
*   Executive Summary & Key KPI cards (Total records, best model name, and $R^2$ score).
*   Comparative model performance metrics table.
*   Exploratory data visualizations (Figures 1 and 2 side-by-side).
*   Prediction scatter plot (Figure 3) and key structural findings.

*Note: The PDF is compiled headlessly via LibreOffice to guarantee clean page flow and high-fidelity rendering.*

## How to Run the Pipeline

### Prerequisites
Make sure you have Jupyter and the standard Python data science stack installed:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn nbformat
```
To enable automated PDF conversion, ensure `libreoffice` is installed on your Linux system:
```bash
sudo apt-get install libreoffice
```

### Execution
You can run the entire pipeline programmatically from the terminal to train the models, save the charts, and generate the PDF report:
```bash
jupyter nbconvert --to notebook --execute analysis.ipynb --inplace
```
Alternatively, open `analysis.ipynb` in your Jupyter Notebook/JupyterLab environment and run all cells sequentially.
