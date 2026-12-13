# 🚦 Smart Queue Analysis System Using Unsupervised Machine Learning

An interactive, multi-location queue analysis system that uses **K-Means Clustering** to identify congestion patterns across Banks, Colleges, Hospitals, and Railway Stations.

## 📌 Project Overview

The Smart Queue Analysis System is a Data Science project designed to analyze historical queue data and identify different levels of congestion.

The system uses Unsupervised Machine Learning to group queue conditions into three categories:

- 🟢 Low Congestion
- 🟡 Medium Congestion
- 🔴 High Congestion

An interactive Streamlit dashboard allows users to explore queue patterns, compare locations, analyze peak hours, and classify new queue observations.

## 🎯 Project Objectives

- Analyze queue conditions across multiple locations.
- Identify congestion patterns using K-Means clustering.
- Compare queue lengths and waiting times.
- Identify peak and non-peak hours.
- Develop separate ML models for each location.
- Build an interactive dashboard for data visualization.
- Classify new queue observations based on historical patterns.

## 🏢 Locations Covered

| Location    | Analysis                       |
| ----------- | ------------------------------ |
| 🏦 Bank     | Customer queue analysis        |
| 🎓 College  | Student service queue analysis |
| 🏥 Hospital | Patient queue analysis         |
| 🚆 Railway  | Passenger queue analysis       |

## 🛠️ Technologies Used

| Technology   | Purpose                        |
| ------------ | ------------------------------ |
| Python       | Programming                    |
| Pandas       | Data cleaning and manipulation |
| NumPy        | Numerical operations           |
| Scikit-learn | Machine Learning               |
| K-Means      | Unsupervised clustering        |
| Matplotlib   | Data visualization             |
| Seaborn      | Statistical visualization      |
| Plotly       | Interactive charts             |
| Streamlit    | Web dashboard                  |
| Joblib       | Model saving and loading       |

## 🤖 Machine Learning Algorithm

### K-Means Clustering

K-Means is an Unsupervised Machine Learning algorithm used to group similar data points into clusters.

In this project, three clusters are created for each location:

1. Low Congestion
2. Medium Congestion
3. High Congestion

The clustering process uses six features:

- Arrivals per Hour
- Counters Open
- Average Service Time
- Queue Length
- Crowd Density
- Average Waiting Time

The features are standardized before clustering. Congestion labels are assigned using normalized queue length, waiting time and crowd density indicators.

## 📊 Dashboard Features

### 1. Overview

- Total queue records
- Average queue length
- Average waiting time
- Overall congestion insights

### 2. Location Analysis

- Compare four locations
- Analyze queue conditions
- Visualize location-wise performance

### 3. Congestion Insights

- Low, Medium and High congestion distribution
- Congestion pattern analysis

### 4. Peak Hour Analysis

- Identify busy hours
- Analyze hourly queue patterns

### 5. Data Explorer

- Explore queue records
- Filter data
- Download CSV files

### 6. ML Prediction Workspace

- Select a location
- Enter queue measurements
- Generate congestion classification
- View predicted congestion category

## 🔄 Project Workflow

```text
Data Collection
      |
      v
Data Cleaning
      |
      v
Data Integration
      |
      v
Exploratory Data Analysis
      |
      v
Feature Preprocessing
      |
      v
Feature Standardization
      |
      v
K-Means Clustering
      |
      v
Model Evaluation
      |
      v
Model Training and Testing
      |
      v
Streamlit Dashboard
      |
      v
ML Prediction
```

## 📁 Project Structure

```text
Smart_Queue_Analysis/
│
├── dataset/
│   ├── bank_queue_data.csv
│   ├── college_queue_data.csv
│   ├── hospital_queue_data.csv
│   └── railway_queue_data.csv
│
├── cleaned_data/
│   ├── master_queue_data.csv
│   ├── clustering_ready.csv
│   └── clustered_queue_data.csv
│
├── scripts/
│   ├── data_cleaning.py
│   ├── data_integration.py
│   ├── eda_analysis.py
│   ├── feature_preprocessing.py
│   └── kmeans_clustering.py
│
├── models/
│   ├── bank_model.pkl
│   ├── college_model.pkl
│   ├── hospital_model.pkl
│   └── railway_model.pkl
│
├── app.py
├── train_models.py
├── test_models.py
├── model_evaluation.py
├── cluster_visualization.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Open the Project

```bash
cd Smart_Queue_Analysis
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Train the Machine Learning Models

```bash
python train_models.py
```

### Step 5: Run the Dashboard

```bash
streamlit run app.py
```

Open the local Streamlit URL displayed in your terminal.

## 📈 Results

The system is designed to:

- Identify queue congestion patterns.
- Group similar queue conditions into three clusters.
- Compare queue behavior across four locations.
- Identify busy periods using historical hourly data.
- Classify new queue observations using trained K-Means models.

*Actual model evaluation scores and screenshots can be added after final verification.*

## ⚠️ Limitations

- The system analyzes historical queue data.
- It does not currently connect to live queue monitoring systems.
- K-Means identifies patterns rather than guaranteeing future waiting times.
- Results depend on dataset quality and representativeness.
- Dataset sources and authenticity should be verified and acknowledged.

## 🚀 Future Enhancements

- Real-time queue monitoring.
- Advanced congestion analysis.
- Integration of DBSCAN and other clustering algorithms.
- More locations and service departments.
- Advanced dashboard analytics.
- Improved predictive capabilities.

## 🎓 Academic Project

**Project Title:** Smart Queue Analysis System Using Unsupervised Machine Learning

**Domain:** Data Science and Machine Learning

**Project Type:** Academic / Data Science Project

## 👨‍💻 Author

**Lalit Kumawat**

Data Science Student

---

⭐ If you find this project interesting, consider giving the repository a star!

