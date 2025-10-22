# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
#for dirname, _, filenames in os.walk('/kaggle/input'):
#    for filename in filenames:
#        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import random

#Empty GPU
torch.cuda.empty_cache()

#Load model and tokenizer
model_name = "kms7530/chemeng_phi-3-mini-4k-instruct-bnb-4bit_16_4_100_1_nonmath"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

#Generate CLIP-Friendly captions
def genera_descrizione_clip(caratteristiche, max_length=500):
    prompt = ("You are a helpful assistant that describes photos of white blood cells. Based on the following characteristics, generate a description of a photo of a white blood cell: " +
              caratteristiche + ". Start immediately in this line with 'Photo of a white blood cell' and make sure to not make any observation or comment. " +
              "Keep it short and concise, don't give insights and when you finish describing the white blood cell write the word 'Done'.")
    input = tokenizer(prompt,
                       return_tensors="pt", 
                       padding=True,
                       truncation = True,
                       max_length=512
                       )

    input = {key: value.to(device) for key, value in input.items()}

    output = model.generate(
        input["input_ids"],
        attention_mask=input["attention_mask"],
        max_length=max_length,
        num_return_sequences=1,
        top_k=50,
        do_sample=True,
        pad_token_id=tokenizer.pad_token_id 
    )

    stop_sequence = 'Done'
    result= tokenizer.decode(output[0], skip_special_tokens=True)

    result = result.replace(prompt, '')

    if stop_sequence in result:
        result = result.split(stop_sequence)[0] + stop_sequence

    result = result.replace('\n', '')

    result = result.replace("Done", '')
    
    print(f"Generated phrase: {result}")
    return result.strip()

#Function used to shuffle the order of the elements in the caption, to improve generalization
def sparse_chain(*strings):
    lista_stringhe = list(strings)
    random.shuffle(lista_stringhe)
    return ''.join(lista_stringhe)

#Load the CSV
print("Loading CSV...")
df = pd.read_csv("/kaggle/input/sezioni/sezione_1.csv")
print("CSV loaded.")

#Generate a caption for each row
descrizioni = []

counter = 0

#Extract features, shuffle them and incorporate them to the LLM prompt.
#Then, generate the caption and append it to the CSV
for _, row in df.iterrows():
        type = f"{row['label']}"
        cellsize = f", cell size: {row['cell_size']}"
        cellshape = f", cell shape: {row['cell_shape']}"
        nucleusshape = f", nucleus shape: {row['nucleus_shape']}"
        nuclear_cytoplasmic_ratio = f", nuclear cytoplasmic_ratio: {row['nuclear_cytoplasmic_ratio']}"
        chromatin_density = f", chromatin density: {row['chromatin_density']}"
        cytoplasm_vacuole = f", cytoplasm vacuole presence: {row['cytoplasm_vacuole']}"
        cytoplasm_texture = f", cytoplasm texture: {row['cytoplasm_texture']}"
        cytoplasm_colour = f", cytoplasm colour: {row['cytoplasm_colour']}"
        granularity = f", granularity: {row['granularity']}, granule type: {row['granule_type']}, granule colour: {row['granule_colour']}"
        caratteristiche = type + sparse_chain(cellsize + cellshape, nucleusshape + nuclear_cytoplasmic_ratio, chromatin_density, cytoplasm_colour + cytoplasm_texture + cytoplasm_vacuole, granularity)
        counter = counter + 1
        print("\nparte 1, " + str(counter) + "\n")
        frase = genera_descrizione_clip(caratteristiche)
        descrizioni.append(frase)
        

#Add the column 'Descrizione'
df['description'] = descrizioni

#Save the updated CSV
df.to_csv("pt_1_dataset_con_descrizioni_clip_Rombos-LLM-V2.5-Qwen-3b.csv", index=False)

print("Captions generated and saved in file pt_1_dataset_con_descrizioni_clip_Rombos-LLM-V2.5-Qwen-3b.csv'.")

