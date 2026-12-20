# Spam Email Detection System

[**Open Live App**](https://mlproject-karansahu.streamlit.app/)

A beginner-friendly college machine learning project that classifies email messages as Ham (0) or Spam (1). The project compares Multinomial Naive Bayes with Logistic Regression using TF-IDF text features.

## Objectives

- Explore and clean an email dataset.
- Visualize message lengths, word counts, and class patterns.
- Convert text into TF-IDF numerical features.
- Train and compare two introductory classification algorithms.
- Reuse the same text preprocessing and fitted model for new messages.

## Dataset

The supplied emails.csv has 5,728 rows and two columns: text (email body) and spam (0 = Ham, 1 = Spam). Initial inspection found 4,360 Ham and 1,368 Spam messages, no missing values, and 33 duplicate text-label records. The training script removes duplicate records before splitting, so its training size and class counts are based on 5,695 records.

## Methodology

1. Inspect sample records, data types, summary statistics, missing values, duplicates, and class counts.
2. Explore class counts, message lengths, word counts, word clouds, and class-wise length comparisons.
3. Lowercase email text, replace punctuation/digits/special characters with spaces, remove English stopwords, and normalize whitespace.
4. Use TF-IDF to represent words numerically. TF-IDF is fitted inside each model pipeline on training data only to prevent test-data leakage.
5. Use an 80/20 train/test split with stratify=y and a fixed random seed.
6. Compare Multinomial Naive Bayes and Logistic Regression using accuracy, precision, recall, F1-score, confusion matrices, and classification reports.
7. Select the model with the highest test Spam F1-score and save the complete prediction pipeline plus its vectorizer using Joblib.

## Exploratory Data Analysis

The notebook includes a Ham/Spam countplot, message-length and word-count distributions, separate word clouds, and boxplots comparing length and word count across classes. Dataset inspection shows the classes are not evenly represented, so the split is stratified.

## Algorithms

- **Multinomial Naive Bayes:** a simple probabilistic baseline that works well with word-count and TF-IDF features.
- **Logistic Regression:** a linear classifier that estimates the probability of the Spam class from the TF-IDF features.

## Model results

Model metrics are generated from the supplied data and fixed split when train.py runs. The environment used to prepare this repository did not allow the Python executable to start, so no model score is reported here. Run the training command below to produce the real results in the terminal and models/evaluation_results.json; do not treat unexecuted example values as measured results.

## Installation

Use Python 3.9 or newer. From this project directory, create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run the project

Train and evaluate both models:

```bash
python train.py
```

Launch the Streamlit application:

```bash
streamlit run app.py
```

Open spam_analysis.ipynb in Jupyter Notebook or VS Code and run its cells in order for the guided analysis.

## Project files

- spam_analysis.ipynb — question-based analysis and model workflow.
- train.py — reproducible training, comparison, and Joblib export.
- app.py — dataset overview, charts, model metrics, and interactive prediction.
- text_preprocessing.py — shared text cleaning used for training and prediction.
- emails.csv — supplied dataset.
- models/ — generated model, vectorizer, and evaluation metrics after training.
- screenshots/ — add application screenshots after running the app.

## Screenshots

No screenshots are included yet because the application could not be launched in the preparation environment. Add screenshots of the dataset overview, model comparison, and a sample prediction to screenshots/ after running the app.
