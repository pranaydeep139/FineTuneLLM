"""
Simple chatbot using Ollama with Mixtral model.
Maintains a history of the last 5 messages.
"""

import requests
import json
from collections import deque

# Ollama API endpoint
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "mixtral"
MAX_HISTORY = 5  # Keep last 5 message pairs (user + assistant)


def chat_with_ollama(messages: list) -> str:
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": 0.7
    }
    response = requests.post(OLLAMA_URL, json=payload)
    return response.json()["choices"][0]["message"]["content"]


def main():
    print("=" * 50)
    print("🤖 Mixtral Chatbot (5 message history)")
    print("=" * 50)
    print("Type 'quit' or 'exit' to end the conversation.")
    print("Type 'clear' to reset conversation history.")
    print("-" * 50)
    
    # Use deque to automatically limit history size
    # Each "message pair" = 2 messages (user + assistant), so max 10 messages total
    conversation_history = deque(maxlen=MAX_HISTORY * 2)
    
    while True:
        try:
            user_input = input("\n👤 You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nGoodbye! 👋")
            break
            
        if not user_input:
            continue
            
        if user_input.lower() in ['quit', 'exit']:
            print("\nGoodbye! 👋")
            break
            
        if user_input.lower() == 'clear':
            conversation_history.clear()
            print("🗑️  Conversation history cleared!")
            continue
        
        # Add user message to history
        conversation_history.append({
            "role": "user",
            "content": user_input
        })
        
        # Get response from Ollama
        print("\n🤖 Mixtral: ", end="", flush=True)
        response = chat_with_ollama(list(conversation_history))
        print(response)
        
        # Add assistant response to history
        conversation_history.append({
            "role": "assistant",
            "content": response
        })
        
        # Show current history size (for debugging/info)
        msg_pairs = len(conversation_history) // 2
        print(f"\n   [History: {msg_pairs}/{MAX_HISTORY} message pairs]")


if __name__ == "__main__":
    main()
