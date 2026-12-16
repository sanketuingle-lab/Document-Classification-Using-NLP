# Document Classification Using NLP Techniques

## Introduction  
Document Classification Using NLP Techniques is a Python-based machine learning project, The main purpose of this project is to classify text documents
into different categories automatically.This project uses Natural Language Processing (NLP) techniques to understand text and predict its category.
it classifies documents into Technology, Sports, Business, and Education.

## Project Objectives
 1.To understand the basic concepts of Natural Language Processing.
 2.To clean and process text data.
 3.To convert text into numerical features.
 4.To classify documents using machine learning.
 5.To create a simple web application for text classification.

 ## Technologies Used
 1.Python
 2.Pandas
 3.numpy
 4.scikit-learn
 5.matplotlib
 6.joblib
 7.streamlit

 ## Categories
 The project supports the following four categories: Technology,sports,Business,Education 

 ## Project Structure 
 Document_Classification_NLP/
│
├── dataset/
│   └── data.csv
│
├── model/
│   ├── classifier.pkl
│   └── tfidf.pkl
│
├── train.py
├── predict.py
├── app.py
├── requirements.txt
├── confusion_matrix.png
├── .gitignore
└── README.md

## How to Run the Project
Step 1: Clone the Repository
git clone https://github.com/sanketuingle-lab/Document-Classification-Using-NLP.git
Step 2: Open Project Folder
cd Document-Classification-Using-NLP
Step 3: Create Virtual Environment
python -m venv venv
Step 4: Activate Environment (Windows)
venv\Scripts\activate
Step 5: Install Libraries
pip install -r requirements.txt
Step 6: Run the Application
python -m streamlit run app.py

Open the application at http://localhost:8501.

## Model Accuracy
The model achieved 66.67% accuracy on the test dataset (8 correct predictions out of 12).

## Author
Sanket Ingle 
GitHub: https://github.com/sanketuingle-lab