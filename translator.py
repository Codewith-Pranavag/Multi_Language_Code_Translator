
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

# Detect hardware
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

print(f"Loading tokenizer on {device}...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Loading model...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=dtype
)

model.to(device)
model.eval()

print("Model loaded successfully!")


def translate_code(code, source_language, target_language):

    if source_language == target_language:
        raise ValueError("Please select two different languages.")

    messages = [
        {
            "role": "system",
            "content": f"""
You are an expert programming language translator.

Your task is to convert code from {source_language} to {target_language}.

Rules:
1. Preserve the original program logic.
2. Preserve input and output behavior.
3. Use appropriate syntax and best practices of {target_language}.
4. Correctly convert loops, functions, arrays, classes and data structures.
5. Handle language-specific features appropriately.
6. Do not add unnecessary explanations.
7. Return only the converted {target_language} code.
8. Do not include Markdown code fences.
9. Make sure the result is valid {target_language} code.
"""
        },
        {
            "role": "user",
            "content": f"""
Convert this {source_language} code into {target_language}:

{code}
"""
        }
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True
    )

    inputs = inputs.to(device)

    print(f"Converting {source_language} to {target_language}...")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=768,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    input_length = inputs["input_ids"].shape[-1]
    generated_tokens = outputs[0][input_length:]

    result = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return result.strip()
