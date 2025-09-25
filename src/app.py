import runpod
import torch
from transformers import AutoTokenizer, AutoModel
import json
import os

# Check if GPU is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load model and tokenizer (example with a lightweight model)
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def load_model():
    """Load the model and tokenizer"""
    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    
    # Move model to GPU if available
    model = model.to(device)
    print(f"Model loaded on {device}")
    
    return model, tokenizer

# Global variables for model and tokenizer
model, tokenizer = load_model()

def handler(event):
    """
    This is the handler function that will be called by RunPod
    """
    try:
        # Get input from the event
        input_text = event.get("input", {}).get("text", "")
        
        if not input_text:
            return {
                "error": "No input text provided"
            }
        
        # Tokenize input
        inputs = tokenizer(input_text, return_tensors="pt", padding=True, truncation=True)
        
        # Move inputs to the same device as model
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Get model outputs
        with torch.no_grad():
            outputs = model(**inputs)
            # Get the last hidden state
            embeddings = outputs.last_hidden_state.mean(dim=1)
        
        # Convert to CPU for JSON serialization
        embeddings_cpu = embeddings.cpu().numpy().tolist()
        
        return {
            "embeddings": embeddings_cpu,
            "device_used": str(device),
            "input_length": len(input_text)
        }
        
    except Exception as e:
        return {
            "error": str(e)
        }

# Start the serverless function
if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})