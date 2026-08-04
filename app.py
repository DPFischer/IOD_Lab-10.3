import streamlit as st
import pandas as pd
import joblib

from utils import preprocessor  # required for joblib.load() to unpickle the pipeline correctly

st.title('Sentiment Analysis')
st.write("Enter a review below and the model will predict whether it's positive or negative.")

model = joblib.load('model.joblib')

user_input = st.text_area('Review text')

if st.button('Predict'):
    if user_input.strip():
        prediction = model.predict(pd.Series([user_input]))[0]
        label = 'Positive 🙂' if prediction == 1 else 'Negative 🙁'
        st.subheader(f'Prediction: {label}')
    else:
        st.warning('Please enter some text first.')