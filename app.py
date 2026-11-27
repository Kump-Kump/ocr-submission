import argparse
from pathlib import Path
import os
import json
from PIL import Image
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

#
parser = argparse.ArgumentParser()

#
parser.add_argument("--input-image", required=True)

#
args = parser.parse_args()

#making smart path out of input path
p = Path(args.input_image)

#taking the base filename from path
stem = p.stem

#creating output path from taken base
output_path = f"/app/output/{stem}_output.json"




#opening image
image = Image.open(f"{args.input_image}").convert('RGB')

#A string variable for the model name
model_id = "Qwen/Qwen2.5-VL-3B-Instruct"

#Loading model onto the AMD GPU
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, 
                                                   torch_dtype="auto",
                                                   device_map='auto')
#Loading the processor
processor = AutoProcessor.from_pretrained(model_id)

#Adding Prompt
prompt = "You will read see car registration plates or street signs. For car registration, it is important to include everything that will be seen on the main part of the car plate. What to not read for car plates: for example, American cars frequently include state name at the top part of plate and some state nickname or a random word anywhere else as well. What to read for car plates: main sign, including chinese characters. (Rule of thumb: highly likely is that car plate code will be displayed in one line). For street signs: include everything, display only what is on the street sign, not more, not less. Return only the characters present in the image, in reading order. Do not add labels, prefixes, units or explanation. Where text runs across multiple lines, read top to bottom and join the lines with a single space."

#Adding messages list
content = [{"type": "image", "image": image}, {"type": "text", "text": prompt}]

#Translating messages into GPU numbers
text = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                     add_generation_prompt=True)

#Inputs
inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt").to("cuda")

#output_text
generated_ids = model.generate(**inputs, max_new_tokens=32)
trimmed = generated_ids[:, inputs.input_ids.shape[1]:]

#automatically creating output folder if it does not exist
os.makedirs(f"/app/output", exist_ok=True)

#Creating Dummy Dictionary
data_dict = {
    "text":"7ABC123",
    "confidence":0.94
    }

data_dict["text"] = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

with open(f"{output_path}", "w", encoding="utf-8") as file_object:
    json.dump(data_dict, file_object, ensure_ascii=False, indent=2)
# print(args.input_image)
# print(output_path)
# print(image.size)