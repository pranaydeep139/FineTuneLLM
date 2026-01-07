"""
Flask web UI for llama.cpp Qwen Chatbot with streaming
Uses llama-server's OpenAI-compatible API
"""

from flask import Flask, render_template, request, jsonify, Response
from collections import deque
import requests
import json

app = Flask(__name__)

# Ollama settings
OLLAMA_URL = "http://localhost:8080/v1/chat/completions"
MODEL_NAME = "qwen2.5-32b"
MAX_HISTORY = 5

# Store conversation history
conversation_history = deque(maxlen=MAX_HISTORY * 2)


def stream_chat(messages: list):
    """Stream response from llama-server (OpenAI-compatible API)."""
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": True,
        "temperature": 0.7
    }
    
    try:
        response = requests.post(OLLAMA_URL, json=payload, stream=True, timeout=120)
        response.raise_for_status()
        
        full_response = ""
        for line in response.iter_lines():
            if line:
                # Decode bytes to string if needed
                line_text = line.decode('utf-8') if isinstance(line, bytes) else line
                
                # Handle SSE format: lines start with "data: "
                if line_text.startswith('data: '):
                    line_text = line_text[6:]  # Remove "data: " prefix
                
                # Check for stream end signal
                if line_text.strip() == '[DONE]':
                    break
                
                try:
                    data = json.loads(line_text)
                    # OpenAI format: choices[0].delta.content
                    if "choices" in data and len(data["choices"]) > 0:
                        delta = data["choices"][0].get("delta", {})
                        chunk = delta.get("content", "")
                        if chunk:
                            full_response += chunk
                            yield f"data: {json.dumps({'chunk': chunk})}\n\n"
                        
                        # Check if this is the final chunk
                        if data["choices"][0].get("finish_reason"):
                            break
                except json.JSONDecodeError:
                    continue
        
        # Signal completion and return full response for history
        yield f"data: {json.dumps({'done': True, 'full_response': full_response})}\n\n"
        
    except requests.exceptions.ConnectionError:
        yield f"data: {json.dumps({'error': 'Cannot connect to llama-server. Make sure it is running.'})}\n\n"
    except Exception as e:
        yield f"data: {json.dumps({'error': str(e)})}\n\n"


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/chat', methods=['POST'])
def chat():
    user_message = request.json.get('message', '').strip()
    
    if not user_message:
        return jsonify({'error': 'Empty message'}), 400
    
    # Add user message to history
    conversation_history.append({
        "role": "user",
        "content": user_message
    })
    
    return Response(
        stream_chat(list(conversation_history)),
        mimetype='text/event-stream',
        headers={
            'Cache-Control': 'no-cache',
            'X-Accel-Buffering': 'no'
        }
    )


@app.route('/save_response', methods=['POST'])
def save_response():
    """Save assistant response to history after streaming completes."""
    response_text = request.json.get('response', '').strip()
    if response_text:
        conversation_history.append({
            "role": "assistant",
            "content": response_text
        })
    return jsonify({
        'status': 'saved',
        'history_size': len(conversation_history) // 2
    })


@app.route('/clear', methods=['POST'])
def clear():
    conversation_history.clear()
    return jsonify({'status': 'cleared'})


if __name__ == '__main__':
    app.run(debug=True, port=5000)
