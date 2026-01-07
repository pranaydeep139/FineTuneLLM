# Qwen LoRA Fine-Tuning & Chatbot

A complete pipeline for fine-tuning the **Qwen2.5-7B-Instruct** model using LoRA (Low-Rank Adaptation) and deploying it as a web-based chatbot.

## 📁 Project Structure

```
ollama-try/
├── baseline.py       # Test baseline Qwen model (before fine-tuning)
├── qlora_train.py    # LoRA fine-tuning script
├── after.py          # Test fine-tuned model with LoRA adapter
├── app.py            # Flask chatbot web UI (llama.cpp backend)
├── train.jsonl       # Training data (instruction-response pairs)
├── templates/        # HTML templates for Flask app
├── qwen7b-lora/      # Saved LoRA adapter weights
└── qlora-out/        # Training output & checkpoints
```

## 🚀 Quick Start

### Prerequisites

```bash
pip install torch transformers datasets peft flask requests
```

### 1. Test Baseline Model

Run the base Qwen model without any fine-tuning:

```bash
python baseline.py
```

### 2. Fine-Tune with LoRA

Train a LoRA adapter on your custom dataset:

```bash
python qlora_train.py
```

**Training Configuration:**
- Base Model: `Qwen/Qwen2.5-7B-Instruct`
- LoRA Rank: 8
- Target Modules: `q_proj`, `v_proj`
- Epochs: 3
- Learning Rate: 2e-4

### 3. Test Fine-Tuned Model

Load and test the model with the trained LoRA adapter:

```bash
python after.py
```

### 4. Run Chatbot Web UI

Start the Flask chatbot (requires llama.cpp server running):

```bash
# First, start llama-server on port 8080
# Then run:
python app.py
```

Visit `http://localhost:5000` to interact with the chatbot.

## 📝 Training Data Format

The `train.jsonl` file should contain instruction-response pairs:

```json
{"instruction": "Your prompt here", "response": "Expected response"}
```

## 🔧 Configuration

| File | Key Settings |
|------|--------------|
| `qlora_train.py` | LoRA config, training args, model ID |
| `app.py` | Server URL, model name, history length |

## 💻 Hardware

Scripts are configured for **Apple Silicon (MPS)**. For CUDA, change `device_map="mps"` to `device_map="cuda"`.

## 📦 Output

- **LoRA Adapter**: `qwen7b-lora/`
- **Checkpoints**: `qlora-out/`
