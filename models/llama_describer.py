from transformers import pipeline
from config.settings import LLAMA_MODEL, MAX_TOKENS, DEVICE
import torch


class LlamaDescriber:

    def __init__(self):

        self.pipe = None
        try:
            print(f"Attempting to load Llama model on {DEVICE}...")
            self.pipe = pipeline(
                "text-generation",
                model=LLAMA_MODEL,
                device=0 if DEVICE == "cuda" else -1,
                torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32
            )
            print("Llama model loaded successfully.")
        except Exception as e:
            print(f"Warning: Could not load Llama model: {e}")
            print("Falling back to default descriptions.")
            self.pipe = None

    def describe(self, fruit_name):

        prompt = f"Describe a {fruit_name} fruit briefly."

        if self.pipe is None:
            return f"{fruit_name.capitalize()} is a delicious and healthy fruit."

        try:
            output = self.pipe(
                prompt,
                max_new_tokens=MAX_TOKENS,
                do_sample=True
            )
            text = output[0]["generated_text"]
            # Basic cleanup if prompt is included
            if text.startswith(prompt):
                text = text[len(prompt):].strip()
            return text
        except Exception as e:
            print(f"Error during inference: {e}")
            return f"{fruit_name.capitalize()} is a type of fruit."

