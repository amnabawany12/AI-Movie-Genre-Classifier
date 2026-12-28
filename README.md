# CineAI – AI Movie Genre Classifier

CineAI is a machine learning project that predicts the genre of a movie based on its storyline or description.

## Features
- Accepts movie descriptions as input.
- Preprocesses text using NLP techniques.
- Converts text into numerical features using TF-IDF.
- Predicts movie genres using a Naive Bayes classifier.
- Displays prediction results through a Streamlit web application.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Natural Language Processing (NLP)
- TF-IDF
- Multinomial Naive Bayes
- Streamlit
- Joblib

## Project Structure
```text
AI_Movie_Genre_Classifier/
├── app.py
├── train_model.py
├── movies.csv
├── requirements.txt
├── models/
│   └── movie_genre_model.pkl
└── README.md
```

## How to Run

1. Install the required packages:

```bash
pip install -r requirements.txt
```

2. Train the model:

```bash
python train_model.py
```

3. Start the application:

```bash
streamlit run app.py
```

4. Open the local URL displayed in the terminal.

## Model Evaluation

The current model achieved **45% accuracy** on the test dataset. This is an initial result based on a small dataset of 100 movie descriptions across 10 genres. A larger and more diverse dataset is needed to improve performance.

## Internship Project

Developed as part of the **SAM AI Technologies Internship**.