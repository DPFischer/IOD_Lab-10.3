import regex as re
import en_core_web_sm
from sklearn.base import BaseEstimator, TransformerMixin

nlp = en_core_web_sm.load()


def clean_text(text):
    '''
    Collapse repeated whitespace/newlines to a single space and strip double quotes.
    '''
    text = re.sub(r'\s\s+|\n\n+', ' ', text)
    text = re.sub(r'"', '', text)
    return text


def convert_text(text):
    '''
    Clean and normalise a single string of text for modelling: remove stop words, punctuation, and digits, but retain named entities,
    and return the lemmatised form of the remaining words in lower case.
    '''
    # Run the text through spaCy's pipeline to get a Doc of Token objects, each carrying useful attributes (is_stop, is_punct, ent_type_, lemma_, etc.)
    doc = nlp(text)
    # Build a list of lowercased lemmas, keeping a token only if:
    #   - it passes all three exclusion checks (not a stop word, not punctuation, not a digit), OR
    #   - it's part of a named entity (ent_type_ is non-empty), which overrides the exclusion checks so entities always survive
    lemmas = [t.lemma_.lower() for t in doc if (not t.is_stop and not t.is_punct and not t.is_digit) or t.ent_type_ != '']
    # Join the surviving lemmas back into a single space-separated string, since each row needs to be a string (not a list) for the vectorisers used later
    return ' '.join(lemmas)


class preprocessor(TransformerMixin, BaseEstimator):
    '''
    Sklearn-compatible transformer that applies clean_text and convert_text to a Series of raw text,
    so preprocessing travels inside the pipeline itself rather than living separately from the model.
    '''

    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.apply(clean_text).apply(convert_text)