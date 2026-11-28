# SMS Spam Detection System Using NLP & Machine Learning

A Machine Learning-based NLP application that analyzes SMS messages and classifies them as **Spam** or **Ham (Not Spam)**. The project includes a complete text preprocessing pipeline, model training, evaluation, prediction functionality, and an interactive Streamlit web application.

## Project Overview

SMS spam messages are a common problem in digital communication. Spam messages may contain fraudulent links, promotional offers, financial scams, and misleading information.

This project aims to build an NLP-based text classification system that automatically identifies spam messages and distinguishes them from legitimate messages.

The application allows users to enter an SMS message and receive a prediction through an interactive web interface.

## Key Features

- SMS text classification (Spam / Ham)
- Text preprocessing and cleaning
- NLP-based feature extraction
- Machine Learning model training
- Model evaluation and performance analysis
- Prediction on new SMS messages
- Interactive Streamlit web application
- Modular and reusable Python code

## Project Architecture

```text
nlp_text_classification/
│
├── dataset/
│   └── sms.csv
│
├── models/
│   └── trained_model.pkl
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── app.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| NLP | Text processing and classification |
| Streamlit | Interactive web application |
| Git | Version control |
| GitHub | Source code management |

## Machine Learning Workflow

The project follows a structured Machine Learning pipeline:

### 1. Data Collection

The SMS dataset contains text messages and their corresponding labels.

- Spam: Unwanted or suspicious messages.
- Ham: Legitimate messages.

### 2. Data Preprocessing

The text preprocessing pipeline prepares raw SMS messages for Machine Learning.

Typical preprocessing operations include:

- Text cleaning
- Lowercasing
- Removing unnecessary characters
- Handling missing values
- Preparing text for feature extraction

### 3. Feature Extraction

Text data is converted into numerical representations so that Machine Learning algorithms can process it.

### 4. Model Training

The processed dataset is used to train a text classification model.

### 5. Model Evaluation

The trained model is evaluated using classification metrics such as:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

### 6. Prediction

The trained model predicts whether a new SMS message is Spam or Ham.

## Installation & Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/arif-miah-ai/RAG-application.git
```

### Step 2: Navigate to the Project Directory

```bash
cd RAG-application
```

### Step 3: Create a Virtual Environment

Using Conda:

```bash
conda create -n nlp-text-classification python=3.12 -y
```

Activate the environment:

```bash
conda activate nlp-text-classification
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Train the Model

```bash
python src/train.py
```

### Step 6: Run the Application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

## Application Preview

The Streamlit application provides an interactive interface where users can enter an SMS message and check whether it is Spam or Ham.

<!-- Add your Streamlit application screenshot here -->

```text
screenshots/app.png
```

## Model Performance

Model performance should be reported using actual evaluation results.

| Metric | Score |
|---|---|
| Accuracy | To be updated |
| Precision | To be updated |
| Recall | To be updated |
| F1-score | To be updated |

*Note: Actual evaluation results will be added after running the evaluation pipeline.*

## Future Improvements

- Experiment with different Machine Learning algorithms.
- Improve text preprocessing and feature engineering.
- Add advanced NLP techniques.
- Implement REST API using FastAPI.
- Dockerize the application.
- Deploy the application to a cloud platform.
- Monitor model performance in production.

## Learning Outcomes

Through this project, the following practical skills are demonstrated:

- Building an end-to-end NLP classification pipeline.
- Processing and preparing real-world text data.
- Training and evaluating Machine Learning models.
- Saving and reusing trained models.
- Developing interactive applications with Streamlit.
- Managing projects using Git and GitHub.

## Author

**Arif Miah**

AI Engineer | Machine Learning | Deep Learning | NLP | LLM | Generative AI

GitHub: https://github.com/arif-miah-ai

---

⭐ If you find this project useful, feel free to explore the repository and provide feedback.
