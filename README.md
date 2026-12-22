# Crop-Recommendation-System-Using-ANN-Optuna
# 🌱 Crop Recommendation System Using Artificial Neural Network (ANN) and Optuna

## 🎯 1. Problem Statement

Agricultural productivity depends on soil nutrients and environmental conditions such as temperature, humidity, rainfall, and soil pH. Selecting a suitable crop based on these conditions is important for improving agricultural productivity.

The objective of this project is to develop an Artificial Neural Network (ANN) model that analyzes soil and environmental parameters and recommends the most suitable crop.

The project also uses Optuna for hyperparameter optimization to improve the performance of the ANN model and deploys the trained model using Streamlit.

## 📊 2. Dataset Collection

The Crop Recommendation dataset contains agricultural and environmental parameters used to determine the most suitable crop for cultivation.

**Dataset Features:**

- N – Nitrogen content in soil
- P – Phosphorus content in soil
- K – Potassium content in soil
- Temperature – Environmental temperature in Celsius
- Humidity – Relative humidity percentage
- pH – Soil acidity or alkalinity
- Rainfall – Rainfall in millimeters

**Target Variable:**

- Label – Recommended crop

The dataset contains 2200 records and 22 crop categories.

## 📂 3. Data Understanding

Performed initial data analysis to understand the dataset structure, features, and target variable.

- Checked dataset dimensions and column names.
- Examined data types using `info()`.
- Analyzed statistical properties using `describe()`.
- Identified unique crop categories.
- Examined crop class distribution.

## 📈 4. Exploratory Data Analysis (EDA)

Performed exploratory data analysis to understand the relationship between agricultural parameters and crop recommendations.

- Analyzed crop distribution using count plots.
- Examined feature distributions using histograms.
- Visualized numerical feature relationships using correlation heatmaps.
- Analyzed temperature and other environmental parameters across crop categories using box plots.
- Identified patterns and variations in soil and environmental conditions.

## 🧹 5. Data Preprocessing

Prepared the dataset for ANN model training.

- Separated input features and target variable.
- Encoded crop labels into numerical classes using LabelEncoder.
- Checked for missing values and duplicate records.
- Prepared numerical input features for neural network training.

## ⚖️ 6. Feature Scaling

Applied StandardScaler to standardize numerical input features.

Feature scaling helps the ANN model learn efficiently by bringing input variables onto a comparable scale.

- Fitted the scaler on training data.
- Transformed training, validation, and testing data.
- Saved the scaler for use during Streamlit prediction.

## ✂️ 7. Train-Test Split

Split the dataset into training, validation, and testing subsets.

- 70% Training Data
- 15% Validation Data
- 15% Testing Data

The training data was used to learn model parameters, validation data was used for model tuning, and testing data was used for final performance evaluation.

## 🧠 8. Baseline Artificial Neural Network (ANN)

Developed a baseline ANN model for multiclass crop classification.

**ANN Architecture:**

- Input Layer – 7 Features
- Hidden Layer 1 – 64 Neurons with ReLU
- Hidden Layer 2 – 32 Neurons with ReLU
- Output Layer – 22 Neurons with Softmax

**Model Configuration:**

- Optimizer – Adam
- Loss Function – Sparse Categorical Crossentropy
- Evaluation Metric – Accuracy

The baseline ANN was trained to learn the relationship between soil nutrients, environmental conditions, and crop categories.

## 🔍 9. Optuna Hyperparameter Optimization

Integrated Optuna to automatically search for suitable ANN hyperparameters and improve model performance.

**Hyperparameters Optimized:**

- Number of Hidden Layers
- Number of Neurons
- Learning Rate
- Batch Size
- Dropout Rate

Created an objective function to train ANN models with different hyperparameter combinations.

Used validation accuracy as the optimization objective and selected the best-performing hyperparameter configuration.

## 🚀 10. Optimized ANN Model

Developed an optimized ANN model using the best hyperparameters obtained from Optuna.

- Built the neural network using the selected architecture.
- Applied the optimized learning rate and batch size.
- Used dropout regularization to help reduce overfitting.
- Applied Early Stopping to prevent unnecessary training.
- Trained the optimized ANN using the training dataset.

## 📋 11. Model Evaluation

Evaluated the baseline and optimized ANN models using the testing dataset.

**Evaluation Metrics:**

- Accuracy
- Loss
- Precision
- Recall
- F1-Score

Used a classification report to analyze class-wise performance and a confusion matrix to visualize correct and incorrect crop predictions.

## 📊 12. Model Comparison

Compared the baseline ANN with the Optuna-optimized ANN to analyze the effect of hyperparameter tuning on model performance.

Compared:

- Test Accuracy
- Test Loss

Selected the model based on its actual performance on the testing dataset.

## 💾 13. Model Saving

Saved the trained ANN model and preprocessing components for deployment.

**Saved Files:**

- `crop_recommendation_ann.keras` – Trained ANN model
- `crop_scaler.pkl` – StandardScaler object
- `crop_label_encoder.pkl` – LabelEncoder object

These files are used to process user inputs and generate crop predictions in the Streamlit application.

## 🌐 14. Streamlit Deployment

Developed an interactive web application using Streamlit to make crop recommendations accessible through a user-friendly interface.

**Application Features:**

- Input fields for soil nutrient values.
- Temperature and humidity inputs.
- Soil pH and rainfall inputs.
- Crop recommendation using the trained ANN model.
- Display of predicted crop name.
- Prediction confidence display.

The saved ANN model and preprocessing files are loaded into the Streamlit application to generate predictions.

## 🌾 15. Prediction

The user enters the following agricultural parameters:

- Nitrogen
- Phosphorus
- Potassium
- Temperature
- Humidity
- Soil pH
- Rainfall

The application scales the input values and passes them to the trained ANN model.

The model predicts probabilities for the crop categories, and the crop with the highest predicted probability is displayed as the recommended crop.

## 🏁 16. Conclusion

Successfully developed an ANN-based Crop Recommendation System that predicts suitable crops based on soil nutrients and environmental conditions.

Integrated Optuna hyperparameter optimization to identify suitable neural network configurations and compared the optimized model with the baseline ANN.

The project demonstrates the application of Artificial Neural Networks, hyperparameter optimization, data preprocessing, and model deployment in agriculture.

The Streamlit application provides an interactive interface for generating crop recommendations from user-provided agricultural parameters.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow
- Keras
- Optuna
- Joblib
- Streamlit
- Jupyter Notebook
- Git and GitHub

## 📁 Project Structure

Crop_Recommendation_ANN/

├── Crop_recommendation.csv

├── Crop_Recommendation_ANN.ipynb

├── crop_recommendation_ann.keras

├── crop_scaler.pkl

├── crop_label_encoder.pkl

├── app.py

├── requirements.txt

└── README.md

## ▶️ How to Run the Project

**Step 1: Clone the Repository**

```bash
git clone https://github.com/your-username/Crop_Recommendation_ANN.git
```

**Step 2: Navigate to the Project Folder**

```bash
cd Crop_Recommendation_ANN
```

**Step 3: Install Required Libraries**

```bash
pip install -r requirements.txt
```

**Step 4: Run the Streamlit Application**

```bash
streamlit run app.py
```

**Step 5: Generate Crop Recommendations**

Enter the soil and environmental parameters in the application and click the Recommend Crop button to obtain the prediction.

## 👩‍💻 Project Outcome

Built an end-to-end crop recommendation application using ANN and Optuna, covering data analysis, preprocessing, model development, optimization, evaluation, and interactive deployment using Streamlit.

---

**Developed by:** Geetha Sridevi

**Project Domain:** Artificial Intelligence | Machine Learning | Deep Learning | Agriculture
