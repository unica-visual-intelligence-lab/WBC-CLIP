import gc
import cv2
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from tqdm import tqdm
from transformers import BertTokenizer, AutoTokenizer
import matplotlib.pyplot as plt

from PIL import Image
import os
import numpy as np

import config as CFG
import dataset as Dataset
from main import build_loaders
from CLIP import CLIPModel

def find_most_similar_word(image_name, bag_of_words, model, tokenizer, image_embeddings, image_filenames):
   

    # Find image index
    try:
        image_idx = image_filenames.index(image_name)
    except ValueError:
        raise ValueError(f"Image {image_name} not found in the image_filenames list.")
    
    # Retrieve the embeddings of that image
    image_embedding = image_embeddings[image_idx].unsqueeze(0)  # Shape: (1 x D)
    image_embedding = F.normalize(image_embedding, p=2, dim=-1)  # Normalizzazione

    # Calculate the embeddings of every word provided
    word_embeddings = []
    for word in bag_of_words:
        encoded_word = tokenizer([word], truncation=True, max_length=512, padding="max_length", return_tensors="pt")
        with torch.no_grad():
            text_features = model.text_encoder(
                input_ids=encoded_word["input_ids"].to(CFG.device),
                attention_mask=encoded_word["attention_mask"].to(CFG.device)
            )
            text_embedding = model.text_projection(text_features)
            word_embeddings.append(F.normalize(text_embedding, p=2, dim=-1))

    word_embeddings = torch.cat(word_embeddings, dim=0)  # Shape: (len(bag_of_words) x D)

    # Calculate cosin similarity
    similarities = torch.mm(image_embedding, word_embeddings.T).squeeze(0)  # Shape: (len(bag_of_words),)
    
    # Find and return the most similar
    max_idx = torch.argmax(similarities).item()
    most_similar_word = bag_of_words[max_idx]

    return most_similar_word

def find_most_similar_embedding(unique_image_id, bag_of_words, word_embeddings, image_embeddings, image_filenames):
    # Find the index of the image
    try:
        image_idx = image_filenames.index(unique_image_id)
    except ValueError:
        raise ValueError(f"Image {unique_image_id} not found in the image_filenames list.")
    
    # Get the image crop's embeddings
    image_embedding = image_embeddings[image_idx].unsqueeze(0)  # Shape: (1 x D)
    image_embedding = F.normalize(image_embedding, p=2, dim=-1)  # Normalizzazione

    # Calculate cosin similarity
    similarities = torch.mm(image_embedding, word_embeddings.T).squeeze(0)  # Shape: (len(bag_of_words),)
    
    # Find and return most similar
    max_idx = torch.argmax(similarities).item()
    most_similar_word = bag_of_words[max_idx]

    return most_similar_word


def get_image_embeddings(valid_df, model_path):
    tokenizer = BertTokenizer.from_pretrained(CFG.text_tokenizer)
    valid_loader = build_loaders(valid_df, tokenizer, mode="valid")

    
    
    model = CLIPModel().to(CFG.device)
    model.load_state_dict(torch.load(model_path, map_location=CFG.device))
    model.eval()
    
    valid_image_embeddings = []
    with torch.no_grad():
        for batch in tqdm(valid_loader):
            image_features = model.image_encoder(batch["image"].to(CFG.device))
            image_embeddings = model.image_projection(image_features)
            valid_image_embeddings.append(image_embeddings)
    return model, torch.cat(valid_image_embeddings)


def find_matches(model, image_embeddings, query, image_filenames, n=9):
    tokenizer = BertTokenizer.from_pretrained(CFG.text_tokenizer)
    encoded_query = tokenizer([query], truncation=True, max_length=512, padding="max_length")
    batch = {
        key: torch.tensor(values).to(CFG.device)
        for key, values in encoded_query.items()
    }
    with torch.no_grad():
        text_features = model.text_encoder(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
        )
        text_embeddings = model.text_projection(text_features)
    
    image_embeddings_n = F.normalize(image_embeddings, p=2, dim=-1)
    text_embeddings_n = F.normalize(text_embeddings, p=2, dim=-1)
    dot_similarity = text_embeddings_n @ image_embeddings_n.T
    
    _, indices = torch.topk(dot_similarity.squeeze(0), n * 5)
    matches = [image_filenames[idx] for idx in indices[::5]]

    return matches
    
    _, axes = plt.subplots(3, 3, figsize=(10, 10))
    for match, ax in zip(matches, axes.flatten()):
        image = cv2.imread(f"{CFG.image_path}/{match}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        ax.imshow(image)
        ax.axis("off")
    
    plt.show()

def get_image_embeddings_cropped(valid_df, model_path, image_folder):
    preprocess = Dataset.get_transforms("test")

    model = CLIPModel().to(CFG.device)
    model.load_state_dict(torch.load(model_path, map_location=CFG.device))
    model.eval()
    
    valid_image_embeddings = []
    processed_names = []

    for idx, row in tqdm(valid_df.iterrows(), total=len(valid_df)):
        img_path = os.path.join(image_folder, row['img_name'])
        
        image = Image.open(img_path).convert("RGB")
        
        x, y, w, h = map(int, row['bbox'])

        if w <= 0 or h <= 0:
            print(f"Warning: bbox non valido {row['bbox']} per l'immagine {row['img_name']}")
            continue
        
        cropped_image = image.crop((x, y, x + w, y + h))


        if cropped_image.size[0] == 0 or cropped_image.size[1] == 0:
            print(f"Warning: crop vuoto per l'immagine {row['img_name']} con bbox {row['bbox']}")
            continue

        #histogram matching
        
        transformed = preprocess(image=np.array(cropped_image))
        image_array = transformed["image"]

        if not isinstance(image_array, torch.Tensor):
            image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)
        else:
            image_tensor = image_array

        image_tensor = image_tensor.unsqueeze(0).to(CFG.device) 
        
        with torch.no_grad():
            image_features = model.image_encoder(image_tensor)
            image_embedding = model.image_projection(image_features)
            image_embedding = F.normalize(image_embedding, p=2, dim=-1)

        valid_image_embeddings.append(image_embedding)

        unique_id = f"{row['img_name']}_{row['id']}"  # oppure usare row['cell_id'] se disponibile
        processed_names.append(unique_id)
    
    if len(valid_image_embeddings) == 0:
        raise ValueError("Nessun embedding calcolato: verifica i bounding box e le trasformazioni.")
    
    return model, torch.cat(valid_image_embeddings), processed_names
