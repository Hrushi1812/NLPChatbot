from src.chatbot import Chatbot
import os

def main():
    # Construct path to intents.json
    base_dir = os.path.dirname(os.path.abspath(__file__))
    intents_path = os.path.join(base_dir, 'data', 'intents.json')
    config_path = os.path.join(base_dir, 'config.json')
    
    bot = Chatbot(intents_path, config_path)
    
    print("Chatbot initialized. Type 'quit' to exit.")
    while True:
        user_input = input("You: ")
        if user_input.lower() == 'quit':
            break
        response = bot.get_response(user_input)
        print(f"Bot: {response}")

if __name__ == "__main__":
    main()
