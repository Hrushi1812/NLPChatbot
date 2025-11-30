import json
import random
from src.model import IntentClassifier

class Chatbot:
    def __init__(self, intents_path, config_path):
        self.intents_path = intents_path
        self.config = self.load_config(config_path)
        self.classifier = IntentClassifier(self.config)
        self.intents = []
        self.responses = {}
        self.load_data()

    def load_config(self, path):
        with open(path, 'r') as f:
            return json.load(f)

    def load_data(self):
        with open(self.intents_path, 'r') as f:
            data = json.load(f)
        
        corpus = []
        tags = []
        
        for intent in data['intents']:
            tag = intent['tag']
            self.responses[tag] = intent['responses']
            for pattern in intent['patterns']:
                corpus.append(pattern)
                tags.append(tag)
                
        self.classifier.train(corpus, tags)

    def get_response(self, user_input):
        tag = self.classifier.predict(user_input)
        return random.choice(self.responses[tag])
