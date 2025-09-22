# download_bert_tiny.py

from transformers import AutoModel, AutoTokenizer
import os

# The model we want to download (a very small BERT model)
model_id = "prajjwal1/bert-tiny"
# The local folder where we'll save it
output_dir = "bert-tiny-local"

# Create the directory if it doesn't exist
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

print(f"Downloading model: {model_id}")

# Download and save the tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.save_pretrained(output_dir)

# Download and save the model
# NOTE: We use AutoModel here because bert-tiny isn't a CausalLM,
# but for the purpose of packaging, this is perfectly fine.
model = AutoModel.from_pretrained(model_id)
model.save_pretrained(output_dir)

print(f"\nModel '{model_id}' downloaded successfully!")
print(f"The files are saved in the '{output_dir}' folder.")
print("Now, right-click on the folder and zip it to create your upload file.")