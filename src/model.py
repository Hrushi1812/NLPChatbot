import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from sklearn.preprocessing import LabelEncoder
import numpy as np

class IntentClassifier:
    def __init__(self, config):
        self.config = config
        self.model_name = config.get("model_name", "meta-llama/Llama-3.2-1B")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, token=config.get("hf_token"))
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = None
        self.label_encoder = LabelEncoder()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def train(self, corpus, tags):
        """
        Fine-tunes the Llama model classification head.
        """
        # Encode labels
        encoded_tags = self.label_encoder.fit_transform(tags)
        num_labels = len(set(encoded_tags))
        
        # Load model with classification head
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=num_labels,
            token=self.config.get("hf_token")
        )
        self.model.config.pad_token_id = self.model.config.eos_token_id
        
        # Freeze base model parameters
        # Typically for Llama, we freeze everything except the score/head
        # But AutoModelForSequenceClassification puts a head on top.
        # Let's freeze the backbone.
        for param in self.model.base_model.parameters():
            param.requires_grad = False
            
        self.model.to(self.device)

        # Prepare dataset
        encodings = self.tokenizer(corpus, truncation=True, padding=True, max_length=self.config.get("max_length", 128))
        
        class Dataset(torch.utils.data.Dataset):
            def __init__(self, encodings, labels):
                self.encodings = encodings
                self.labels = labels

            def __getitem__(self, idx):
                item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
                item['labels'] = torch.tensor(self.labels[idx])
                return item

            def __len__(self):
                return len(self.labels)

        dataset = Dataset(encodings, encoded_tags)

        # Training arguments
        training_args = TrainingArguments(
            output_dir='./results',
            num_train_epochs=3, # Minimal epochs for demo
            per_device_train_batch_size=4,
            logging_dir='./logs',
            logging_steps=10,
            use_cpu=not torch.cuda.is_available()
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=dataset,
        )

        trainer.train()

    def predict(self, query):
        """
        Predicts the intent of the query.
        """
        self.model.eval()
        inputs = self.tokenizer(query, return_tensors="pt", truncation=True, padding=True, max_length=self.config.get("max_length", 128))
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        logits = outputs.logits
        predicted_class_id = logits.argmax().item()
        return self.label_encoder.inverse_transform([predicted_class_id])[0]
