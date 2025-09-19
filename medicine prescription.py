# Step 1: Import Required Libraries
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import gradio as gr

# Step 2: Load Model and Tokenizer (Optimized for Low RAM)
model_id = "ibm-granite/granite-3.3-2b-instruct"

tokenizer = AutoTokenizer.from_pretrained(model_id)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16,        # Lower precision saves memory
    device_map="auto",                # Automatically use GPU if available
    low_cpu_mem_usage=True           # Minimize RAM usage
)
model.eval()  # Set to evaluation mode

# Step 3: Prompt Function (Manual template instead of apply_chat_template)
def build_prompt(text):
    return (
        "Extract the following drug-related information from the text:\n"
        "- drug_name\n"
        "- dosage\n"
        "- frequency\n"
        "- duration\n"
        "- instructions\n\n"
        f"Text: \"{text}\"\n\n"
        "Respond only in JSON format."
    )

# Step 4: Inference Function
def extract_drug_info(text):
    prompt = build_prompt(text)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=120,         # Keep short to save memory
            temperature=0.7,
            top_p=0.9,
            do_sample=True
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Remove the original prompt from the output
    response = response.replace(prompt, "").strip()

    return response

# Step 5: Gradio Interface
iface = gr.Interface(
    fn=extract_drug_info,
    inputs=gr.Textbox(
        lines=6,
        placeholder="E.g., Take Paracetamol 500mg every 6 hours for 5 days after meals."
    ),
    outputs="text",
    title="💊 Drug Info Extractor (IBM Granite - Low RAM Safe)",
    description="Extract drug name, dosage, frequency, duration, and instructions using IBM Granite NLP model. Optimized for Google Colab Free."
)

# Step 6: Launch Gradio App
iface.launch(share=True)
