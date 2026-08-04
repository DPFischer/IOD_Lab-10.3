import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline

from utils import preprocessor

# Load the raw training data
df = pd.read_csv('sentiments.csv')

# Build a pipeline that combines preprocessing, TF-IDF vectorising, and the classifier
# into a single object, so app.py only ever needs to call .predict() on raw text.
pipe = make_pipeline(preprocessor(), TfidfVectorizer(), LinearSVC())
pipe.fit(df['text'], df['sentiment'])

# Save the fitted pipeline so it can be reloaded without retraining
joblib.dump(pipe, 'model.joblib')
print('Model saved to model.joblib')