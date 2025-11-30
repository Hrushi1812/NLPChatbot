# Chatbot with Llama 3.2 Integration

This project is a Python-based chatbot that utilizes the Llama 3.2 1B model for intent classification. It is designed to be a simple yet powerful demonstration of integrating Large Language Models (LLMs) into a retrieval-based chatbot framework.

## Project Overview

The chatbot operates by classifying user inputs into predefined intents using a fine-tuned Llama 3.2 1B model. Once an intent is identified, a random response associated with that intent is selected and returned to the user. This approach combines the flexibility of LLMs with the control of structured responses.

## Features

- **Llama 3.2 1B Model**: Leverages the power of the Llama 3.2 1B model for accurate intent classification.
- **Fine-Tuning**: The model's classification head is fine-tuned on the provided dataset while keeping the backbone frozen, ensuring efficient training.
- **Configurable**: Key parameters such as model name, temperature, and token limits are customizable via a JSON configuration file.
- **Extensible**: The project structure allows for easy addition of new intents and patterns.

## Prerequisites

- Python 3.8 or higher
- A Hugging Face account with access to Llama 3.2 models
- A Hugging Face Access Token

## Installation

1.  **Clone the repository** (if applicable) or navigate to the project directory.

2.  **Install Dependencies**:
    Run the following command to install the required Python packages:
    ```bash
    pip install -r requirements.txt
    ```

## Configuration

The project uses a `config.json` file for configuration. You must update this file with your Hugging Face token before running the application.

**config.json**:
```json
{
    "model_name": "meta-llama/Llama-3.2-1B",
    "use_streaming": false,
    "temperature": 0.7,
    "max_length": 128,
    "hf_token": "YOUR_HUGGING_FACE_TOKEN_HERE"
}
```

- `model_name`: The identifier of the model on Hugging Face.
- `use_streaming`: (Placeholder) Enable streaming responses if supported.
- `temperature`: Controls the randomness of the model (relevant for generation, less so for classification but kept for completeness).
- `max_length`: Maximum sequence length for tokenization.
- `hf_token`: Your Hugging Face User Access Token. **Required** for accessing gated models like Llama 3.2.

## Usage

1.  **Prepare Data**:
    Ensure your intents are defined in `data/intents.json`. The format should be:
    ```json
    {
      "intents": [
        {
          "tag": "greeting",
          "patterns": ["Hi", "Hello"],
          "responses": ["Hello!", "Hi there!"]
        }
      ]
    }
    ```

2.  **Run the Chatbot**:
    Execute the main script to start the chatbot:
    ```bash
    python main.py
    ```

3.  **Interact**:
    The chatbot will initialize (this may take a moment to load the model) and prompt you for input. Type your message and press Enter. Type 'quit' to exit.

## Project Structure

- `main.py`: Entry point of the application.
- `config.json`: Configuration file.
- `requirements.txt`: List of dependencies.
- `src/`: Source code directory.
    - `chatbot.py`: Main Chatbot class managing data loading and interaction.
    - `model.py`: Contains the `IntentClassifier` class implementing Llama 3.2 logic.
    - `preprocessing.py`: (Legacy) Text preprocessing utilities.
- `data/`: Data directory.
    - `intents.json`: JSON file containing training data (patterns and responses).

## Troubleshooting

- **Authentication Error**: If you see a 401 or 403 error, ensure your `hf_token` in `config.json` is correct and that you have accepted the license agreement for Llama 3.2 on Hugging Face.
- **Out of Memory**: If you encounter CUDA out of memory errors, try reducing the batch size in `src/model.py` or running on CPU (though significantly slower).
