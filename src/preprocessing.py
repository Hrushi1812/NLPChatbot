import nltk
from nltk.stem import WordNetLemmatizer

# Ensure necessary NLTK data is downloaded
# nltk.download('punkt')
# nltk.download('wordnet')

class TextPreprocessor:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()

    def preprocess(self, text):
        """
        Tokenizes and lemmatizes the input text.
        """
        tokens = nltk.word_tokenize(text.lower())
        return [self.lemmatizer.lemmatize(token) for token in tokens]
