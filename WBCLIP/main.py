import os
import gc
import numpy as np
import pandas as pd
import json
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, f1_score, recall_score
import torch.nn.functional as F

import torch
from torch import nn
from transformers import BertTokenizer, AutoModel, AutoTokenizer

import config as CFG
from dataset import CLIPDataset, get_transforms
from CLIP import CLIPModel
from utils import AvgMeter, get_lr, sparse_chain, caps_match, percentage_calc

import inference
import time


def make_train_valid_dfs():
    dataframe = pd.read_csv(f"{CFG.captions_path}/captions.csv")
    max_id = dataframe["id"].max() + 1 if not CFG.debug else 100
    image_ids = np.arange(0, max_id)
    np.random.seed(42)
    valid_ids = np.random.choice(
        image_ids, size=int(0.2 * len(image_ids)), replace=False
    )
    train_ids = [id_ for id_ in image_ids if id_ not in valid_ids]
    train_dataframe = dataframe[dataframe["id"].isin(train_ids)].reset_index(drop=True)
    valid_dataframe = dataframe[dataframe["id"].isin(valid_ids)].reset_index(drop=True)
    return train_dataframe, valid_dataframe

def make_test_df():
    dataframe = pd.read_csv(f"{CFG.captions_path}/test_set.csv")
    max_id = dataframe["id"].max() + 1 if not CFG.debug else 100
    image_ids = np.arange(0, max_id)
    test_ids = [id_ for id_ in image_ids if True]
    test_dataframe = dataframe[dataframe["id"].isin(test_ids)].reset_index(drop=True)
    return test_dataframe


def build_loaders(dataframe, tokenizer, mode):
    transforms = get_transforms(mode=mode)

    dataset = CLIPDataset(
        dataframe["img_name"].values,
        dataframe["description"].values,
        tokenizer=tokenizer,
        transforms=transforms,
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=CFG.batch_size,
        num_workers=CFG.num_workers,
        shuffle=True if mode == "train" else False,
    )

    return dataloader


def train_epoch(model, train_loader, optimizer, lr_scheduler, step):
    loss_meter = AvgMeter()
    tqdm_object = tqdm(train_loader, total=len(train_loader))
    for batch in tqdm_object:
        batch = {k: v.to(CFG.device) for k, v in batch.items() if k != "caption"}
        loss = model(batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == "batch":
            lr_scheduler.step()

        count = batch["image"].size(0)
        loss_meter.update(loss.item(), count)

        tqdm_object.set_postfix(train_loss=loss_meter.avg, lr=get_lr(optimizer))
    return loss_meter


def valid_epoch(model, valid_loader):
    loss_meter = AvgMeter()

    tqdm_object = tqdm(valid_loader, total=len(valid_loader))
    for batch in tqdm_object:
        batch = {k: v.to(CFG.device) for k, v in batch.items() if k != "caption"}
        loss = model(batch)

        count = batch["image"].size(0)
        loss_meter.update(loss.item(), count)

        tqdm_object.set_postfix(valid_loss=loss_meter.avg)
    return loss_meter

def test1():
    #Load a part of dataset (image, caption)
    test_df = make_test_df()
    #Shuffle it
    test_df = test_df.sample(frac=1).reset_index(drop=True)
    #Get embeddings
    test_df['description'] = "void_description" #Necessario per build_loaders
    model, image_embeddings = inference.get_image_embeddings(test_df, "best.pt")

    #Load the whole dataset with attributes
    df = pd.read_csv('/home/server/workspaces/Python/WBCLIP/Dataset/WBCLIP_Dataset.csv')

    for _, row in test_df.iterrows():
        
        #Estrai un record e generaci un prompt
        lookingfor = df[df['img_name'] == row['img_name']].iloc[0]

        imgname = f"{lookingfor['img_name']}"
        type = f"{lookingfor['label']}"
        cellsize = f", cell size: {lookingfor['cell_size']}"
        cellshape = f", cell shape: {lookingfor['cell_shape']}"
        nucleusshape = f", nucleus shape: {lookingfor['nucleus_shape']}"
        nuclear_cytoplasmic_ratio = f", nuclear cytoplasmic_ratio: {lookingfor['nuclear_cytoplasmic_ratio']}"
        chromatin_density = f", chromatin density: {lookingfor['chromatin_density']}"
        cytoplasm_vacuole = f", cytoplasm vacuole presence: {lookingfor['cytoplasm_vacuole']}"
        cytoplasm_texture = f", cytoplasm texture: {lookingfor['cytoplasm_texture']}"
        cytoplasm_colour = f", cytoplasm colour: {lookingfor['cytoplasm_colour']}"
        granularity = f", granularity: {lookingfor['granularity']}, granule type: {lookingfor['granule_type']}, granule colour: {lookingfor['granule_colour']}"
        prompt = type + sparse_chain(cellsize + cellshape, nucleusshape + nuclear_cytoplasmic_ratio, chromatin_density, cytoplasm_colour + cytoplasm_texture + cytoplasm_vacuole, granularity)

        #Look for n matches
        matches_list = inference.find_matches(model,
                image_embeddings,
                query=prompt,
                image_filenames=test_df['img_name'].values,
                n=3)
        
        #Print prompt and matches, caps lock if correct
        print("Prompt: " + imgname + ", " + prompt)
    
        for match in matches_list:
            record = df[df['img_name'] == match].iloc[0]

            if not record.empty:
                print("Record trovato:")
                m_imgname = caps_match(f"{record['img_name']}", imgname)
                m_type = caps_match(f"{record['label']}", type)
                m_cellsize = caps_match(f", cell size: {record['cell_size']}", cellsize)
                m_cellshape = caps_match(f", cell shape: {record['cell_shape']}", cellshape)
                m_nucleusshape = caps_match(f", nucleus shape: {record['nucleus_shape']}", nucleusshape)
                m_nuclear_cytoplasmic_ratio = caps_match(f", nuclear cytoplasmic_ratio: {record['nuclear_cytoplasmic_ratio']}", nuclear_cytoplasmic_ratio)
                m_chromatin_density = caps_match(f", chromatin density: {record['chromatin_density']}", chromatin_density)
                m_cytoplasm_vacuole = caps_match(f", cytoplasm vacuole presence: {record['cytoplasm_vacuole']}", cytoplasm_vacuole)
                m_cytoplasm_texture = caps_match(f", cytoplasm texture: {record['cytoplasm_texture']}", cytoplasm_texture)
                m_cytoplasm_colour = caps_match(f", cytoplasm colour: {record['cytoplasm_colour']}", cytoplasm_colour)
                m_granularity = caps_match(f", granularity: {record['granularity']}, granule type: {record['granule_type']}, granule colour: {record['granule_colour']}", granularity)
                print(m_imgname + ", " + m_type + m_cellsize + m_cellshape + m_nucleusshape + m_nuclear_cytoplasmic_ratio + m_chromatin_density + 
                        m_cytoplasm_vacuole + m_cytoplasm_texture + m_cytoplasm_colour + m_granularity)
            else:
                print("Record non trovato.")

            print("\n\n")

        time.sleep(10)

def test2(modelname):
    #Load part of the dataset (image, caption)
    test_df = make_test_df()
    #Shuffle the dataset
    test_df = test_df.sample(frac=1).reset_index(drop=True)
    #Get embeddings
    test_df['description'] = "void_description" #Necessario per build_loaders
    model, image_embeddings = inference.get_image_embeddings(test_df, modelname)

    tokenizer = BertTokenizer.from_pretrained(CFG.text_tokenizer)

    img_names_list = test_df['img_name'].tolist()

    possible_labels = ["Eosinophil", "Neutrophil", "Basophil", "Lymphocyte", "Monocyte"]
    possible_cell_sizes = ["big", "small"]
    possible_cell_shapes = ["round", "irregular"]
    possible_nucleus_shapes = ["segmented-multilobed", "segmented-bilobed", "unsegmented-band", "unsegmented-round", "unsegmented-indented", "irregular"]
    possible_nuclear_cytoplasmic_ratios = ["high", "low"]
    possible_chromatin_densities = ["densely", "loosely"]
    possible_cytoplasm_vacuoles = ["yes", "no"]
    possible_cytoplasm_textures = ["clear", "frosted"]
    possible_cytoplasm_colours = ["blue", "light blue", "purple blue"]
    possible_granule_types = ["small", "round", "coarse"]
    possible_granule_colours = ["pink", "red", "purple"]
    possible_granularities = ["granularity: yes", "granularity: no"]

    word_embeddings_labels = []
    for word in possible_labels:
        encoded_word = tokenizer([word], truncation=True, max_length=512, padding="max_length", return_tensors="pt")
        with torch.no_grad():
            text_features = model.text_encoder(
                input_ids=encoded_word["input_ids"].to(CFG.device),
                attention_mask=encoded_word["attention_mask"].to(CFG.device)
            )
            text_embedding = model.text_projection(text_features)
            word_embeddings_labels.append(F.normalize(text_embedding, p=2, dim=-1))

    word_embeddings_labels = torch.cat(word_embeddings_labels, dim=0) 

    word_embeddings_cell_sizes = []
    for word in possible_cell_sizes:
        encoded_word = tokenizer([word], truncation=True, max_length=512, padding="max_length", return_tensors="pt")
        with torch.no_grad():
            text_features = model.text_encoder(
                input_ids=encoded_word["input_ids"].to(CFG.device),
                attention_mask=encoded_word["attention_mask"].to(CFG.device)
            )
            text_embedding = model.text_projection(text_features)
            word_embeddings_cell_sizes.append(F.normalize(text_embedding, p=2, dim=-1))

    word_embeddings_cell_sizes = torch.cat(word_embeddings_cell_sizes, dim=0)  

    word_embeddings_cell_shapes = []
    for word in possible_cell_shapes:
        encoded_word = tokenizer([word], truncation=True, max_length=512, padding="max_length", return_tensors="pt")
        with torch.no_grad():
            text_features = model.text_encoder(
                input_ids=encoded_word["input_ids"].to(CFG.device),
                attention_mask=encoded_word["attention_mask"].to(CFG.device)
            )
            text_embedding = model.text_projection(text_features)
            word_embeddings_cell_shapes.append(F.normalize(text_embedding, p=2, dim=-1))

    word_embeddings_cell_shapes = torch.cat(word_embeddings_cell_shapes, dim=0)  

    word_embeddings_nucleus_shapes = []
    for word in possible_nucleus_shapes:
        encoded_word = tokenizer([word], truncation=True, max_length=512, padding="max_length", return_tensors="pt")
        with torch.no_grad():
            text_features = model.text_encoder(
                input_ids=encoded_word["input_ids"].to(CFG.device),
                attention_mask=encoded_word["attention_mask"].to(CFG.device)
            )
            text_embedding = model.text_projection(text_features)
            word_embeddings_nucleus_shapes.append(F.normalize(text_embedding, p=2, dim=-1))

    word_embeddings_nucleus_shapes = torch.cat(word_embeddings_nucleus_shapes, dim=0)  

    word_embeddings_nuclear_cytoplasmic_ratio = []
    for word in possible_nuclear_cytoplasmic_ratios:
        encoded_word = tokenizer([word], truncation=True, max_length=512, padding="max_length", return_tensors="pt")
        with torch.no_grad():
            text_features = model.text_encoder(
                input_ids=encoded_word["input_ids"].to(CFG.device),
                attention_mask=encoded_word["attention_mask"].to(CFG.device)
            )
            text_embedding = model.text_projection(text_features)
            word_embeddings_nuclear_cytoplasmic_ratio.append(F.normalize(text_embedding, p=2, dim=-1))

    word_embeddings_nuclear_cytoplasmic_ratio = torch.cat(word_embeddings_nuclear_cytoplasmic_ratio, dim=0)

    word_embeddings_chromatin_densities = []
    for word in possible_chromatin_densities:
        encoded_word = tokenizer([word], truncation=True, max_length=512, padding="max_length", return_tensors="pt")
        with torch.no_grad():
            text_features = model.text_encoder(
                input_ids=encoded_word["input_ids"].to(CFG.device),
                attention_mask=encoded_word["attention_mask"].to(CFG.device)
            )
            text_embedding = model.text_projection(text_features)
            word_embeddings_chromatin_densities.append(F.normalize(text_embedding, p=2, dim=-1))

    word_embeddings_chromatin_densities = torch.cat(word_embeddings_chromatin_densities, dim=0)  

    word_embeddings_cytoplasm_vacuoles = []
    for word in possible_cytoplasm_vacuoles:
        encoded_word = tokenizer([word], truncation=True, max_length=512, padding="max_length", return_tensors="pt")
        with torch.no_grad():
            text_features = model.text_encoder(
                input_ids=encoded_word["input_ids"].to(CFG.device),
                attention_mask=encoded_word["attention_mask"].to(CFG.device)
            )
            text_embedding = model.text_projection(text_features)
            word_embeddings_cytoplasm_vacuoles.append(F.normalize(text_embedding, p=2, dim=-1))

    word_embeddings_cytoplasm_vacuoles = torch.cat(word_embeddings_cytoplasm_vacuoles, dim=0)  

    word_embeddings_cytoplasm_textures = []
    for word in possible_cytoplasm_textures:
        encoded_word = tokenizer([word], truncation=True, max_length=512, padding="max_length", return_tensors="pt")
        with torch.no_grad():
            text_features = model.text_encoder(
                input_ids=encoded_word["input_ids"].to(CFG.device),
                attention_mask=encoded_word["attention_mask"].to(CFG.device)
            )
            text_embedding = model.text_projection(text_features)
            word_embeddings_cytoplasm_textures.append(F.normalize(text_embedding, p=2, dim=-1))

    word_embeddings_cytoplasm_textures = torch.cat(word_embeddings_cytoplasm_textures, dim=0)  

    word_embeddings_cytoplasm_colours = []
    for word in possible_cytoplasm_colours:
        encoded_word = tokenizer([word], truncation=True, max_length=512, padding="max_length", return_tensors="pt")
        with torch.no_grad():
            text_features = model.text_encoder(
                input_ids=encoded_word["input_ids"].to(CFG.device),
                attention_mask=encoded_word["attention_mask"].to(CFG.device)
            )
            text_embedding = model.text_projection(text_features)
            word_embeddings_cytoplasm_colours.append(F.normalize(text_embedding, p=2, dim=-1))

    word_embeddings_cytoplasm_colours = torch.cat(word_embeddings_cytoplasm_colours, dim=0)  

    word_embeddings_granule_types = []
    for word in possible_granule_types:
        encoded_word = tokenizer([word], truncation=True, max_length=512, padding="max_length", return_tensors="pt")
        with torch.no_grad():
            text_features = model.text_encoder(
                input_ids=encoded_word["input_ids"].to(CFG.device),
                attention_mask=encoded_word["attention_mask"].to(CFG.device)
            )
            text_embedding = model.text_projection(text_features)
            word_embeddings_granule_types.append(F.normalize(text_embedding, p=2, dim=-1))

    word_embeddings_granule_types = torch.cat(word_embeddings_granule_types, dim=0) 

    word_embeddings_granule_colours = []
    for word in possible_granule_colours:
        encoded_word = tokenizer([word], truncation=True, max_length=512, padding="max_length", return_tensors="pt")
        with torch.no_grad():
            text_features = model.text_encoder(
                input_ids=encoded_word["input_ids"].to(CFG.device),
                attention_mask=encoded_word["attention_mask"].to(CFG.device)
            )
            text_embedding = model.text_projection(text_features)
            word_embeddings_granule_colours.append(F.normalize(text_embedding, p=2, dim=-1))

    word_embeddings_granule_colours = torch.cat(word_embeddings_granule_colours, dim=0) 

    word_embeddings_granularities = []
    for word in possible_granularities:
        encoded_word = tokenizer([word], truncation=True, max_length=512, padding="max_length", return_tensors="pt")
        with torch.no_grad():
            text_features = model.text_encoder(
                input_ids=encoded_word["input_ids"].to(CFG.device),
                attention_mask=encoded_word["attention_mask"].to(CFG.device)
            )
            text_embedding = model.text_projection(text_features)
            word_embeddings_granularities.append(F.normalize(text_embedding, p=2, dim=-1))

    word_embeddings_granularities = torch.cat(word_embeddings_granularities, dim=0) 

    label_correct_list = []
    label_pred_list = []

    cell_size_correct_list = []
    cell_size_pred_list = []

    cell_shape_correct_list = []
    cell_shape_pred_list = []

    nucleus_shape_correct_list = []
    nucleus_shape_pred_list = []

    nuclear_cytoplasmic_ratio_correct_list = []
    nuclear_cytoplasmic_ratio_pred_list = []

    chromatin_density_correct_list = []
    chromatin_density_pred_list = []

    cytoplasm_vacuole_correct_list = []
    cytoplasm_vacuole_pred_list = []

    cytoplasm_texture_correct_list = []
    cytoplasm_texture_pred_list = []

    cytoplasm_colour_correct_list = []
    cytoplasm_colour_pred_list = []

    granularity_correct_list = []
    granularity_pred_list = []
    
    granule_type_correct_list = []
    granule_type_pred_list = []

    granule_colour_correct_list = []
    granule_colour_pred_list = []


    for _, row in test_df.iterrows():
        label_correct_list.append(row['label'])
        label_pred_list.append(inference.find_most_similar_embedding(row['img_name'], possible_labels, word_embeddings_labels, image_embeddings, img_names_list))

        cell_size_correct_list.append(row['cell_size'])
        cell_size_pred_list.append(inference.find_most_similar_embedding(row['img_name'], possible_cell_sizes, word_embeddings_cell_sizes, image_embeddings, img_names_list))

        cell_shape_correct_list.append(row['cell_shape'])
        cell_shape_pred_list.append(inference.find_most_similar_embedding(row['img_name'], possible_cell_shapes, word_embeddings_cell_shapes, image_embeddings, img_names_list))

        nucleus_shape_correct_list.append(row['nucleus_shape'])
        nucleus_shape_pred_list.append(inference.find_most_similar_embedding(row['img_name'], possible_nucleus_shapes, word_embeddings_nucleus_shapes, image_embeddings, img_names_list))

        nuclear_cytoplasmic_ratio_correct_list.append(row['nuclear_cytoplasmic_ratio'])
        nuclear_cytoplasmic_ratio_pred_list.append(inference.find_most_similar_embedding(row['img_name'], possible_nuclear_cytoplasmic_ratios, word_embeddings_nuclear_cytoplasmic_ratio, image_embeddings, img_names_list))

        chromatin_density_correct_list.append(row['chromatin_density'])
        chromatin_density_pred_list.append(inference.find_most_similar_embedding(row['img_name'], possible_chromatin_densities, word_embeddings_chromatin_densities, image_embeddings, img_names_list))

        cytoplasm_vacuole_correct_list.append(row['cytoplasm_vacuole'])
        cytoplasm_vacuole_pred_list.append(inference.find_most_similar_embedding(row['img_name'], possible_cytoplasm_vacuoles, word_embeddings_cytoplasm_vacuoles, image_embeddings, img_names_list))

        cytoplasm_texture_correct_list.append(row['cytoplasm_texture'])
        cytoplasm_texture_pred_list.append(inference.find_most_similar_embedding(row['img_name'], possible_cytoplasm_textures, word_embeddings_cytoplasm_textures, image_embeddings, img_names_list))

        cytoplasm_colour_correct_list.append(row['cytoplasm_colour'])
        cytoplasm_colour_pred_list.append(inference.find_most_similar_embedding(row['img_name'], possible_cytoplasm_colours, word_embeddings_cytoplasm_colours, image_embeddings, img_names_list))

        granularity_correct_list.append(("granularity: " + row['granularity']))
        granularity_pred_list.append(inference.find_most_similar_embedding(row['img_name'], possible_granularities, word_embeddings_granularities, image_embeddings, img_names_list))

        if row['granularity'] == "yes":
            granule_colour_correct_list.append(row['granule_colour'])
            granule_colour_pred_list.append(inference.find_most_similar_embedding(row['img_name'], possible_granule_colours, word_embeddings_granule_colours, image_embeddings, img_names_list))
        
            granule_type_correct_list.append(row['granule_type'])
            granule_type_pred_list.append(inference.find_most_similar_embedding(row['img_name'], possible_granule_types, word_embeddings_granule_types, image_embeddings, img_names_list))

            

    print("label: ")
    print(f'accuracy: {accuracy_score(label_correct_list, label_pred_list)}')
    print(f'precision: {precision_score(label_correct_list, label_pred_list, average="macro", zero_division=0)}')
    print(f'recall: {recall_score(label_correct_list, label_pred_list, average="macro")}')
    label_f1 = f1_score(label_correct_list, label_pred_list, average="macro")
    print(f'f1 score: {label_f1}')
    non_predicted_labels = np.setdiff1d(possible_labels, label_pred_list)
    print("Etichette non predette:", non_predicted_labels)

    print("\ncell_size: ")
    print(f'accuracy: {accuracy_score(cell_size_correct_list, cell_size_pred_list)}')
    print(f'precision: {precision_score(cell_size_correct_list, cell_size_pred_list, average="macro", zero_division=0)}')
    print(f'recall: {recall_score(cell_size_correct_list, cell_size_pred_list, average="macro")}')
    cell_size_f1 = f1_score(cell_size_correct_list, cell_size_pred_list, average="macro")
    print(f'f1 score: {cell_size_f1}')
    non_predicted_cell_sizes = np.setdiff1d(possible_cell_sizes, cell_size_pred_list)
    print("Etichette non predette:", non_predicted_cell_sizes)

    print("\ncell_shape: ")
    print(f'accuracy: {accuracy_score(cell_shape_correct_list, cell_shape_pred_list)}')
    print(f'precision: {precision_score(cell_shape_correct_list, cell_shape_pred_list, average="macro", zero_division=0)}')
    print(f'recall: {recall_score(cell_shape_correct_list, cell_shape_pred_list, average="macro")}')
    cell_shape_f1 = f1_score(cell_shape_correct_list, cell_shape_pred_list, average="macro")
    print(f'f1 score: {cell_shape_f1}')
    non_predicted_cell_shapes = np.setdiff1d(possible_cell_shapes, cell_shape_pred_list)
    print("Etichette non predette:", non_predicted_cell_shapes)

    print("\nnucleus_shape: ")
    print(f'accuracy: {accuracy_score(nucleus_shape_correct_list, nucleus_shape_pred_list)}')
    print(f'precision: {precision_score(nucleus_shape_correct_list, nucleus_shape_pred_list, average="macro", zero_division=0)}')
    print(f'recall: {recall_score(nucleus_shape_correct_list, nucleus_shape_pred_list, average="macro")}')
    nucleus_shape_f1 = f1_score(nucleus_shape_correct_list,  nucleus_shape_pred_list, average="macro")
    print(f'f1 score: {nucleus_shape_f1}')
    non_predicted_nucleus_shapes = np.setdiff1d(possible_nucleus_shapes, nucleus_shape_pred_list)
    print("Etichette non predette:", non_predicted_nucleus_shapes)

    print("\nnuclear_cytoplasmic_ratio ")
    print(f'accuracy: {accuracy_score(nuclear_cytoplasmic_ratio_correct_list, nuclear_cytoplasmic_ratio_pred_list)}')
    print(f'precision: {precision_score(nuclear_cytoplasmic_ratio_correct_list, nuclear_cytoplasmic_ratio_pred_list, average="macro", zero_division=0)}')
    print(f'recall: {recall_score(nuclear_cytoplasmic_ratio_correct_list, nuclear_cytoplasmic_ratio_pred_list, average="macro")}')
    nuclear_cytoplasmic_ratio_f1 = f1_score(nuclear_cytoplasmic_ratio_correct_list, nuclear_cytoplasmic_ratio_pred_list, average="macro")
    print(f'f1 score: {nuclear_cytoplasmic_ratio_f1}')
    non_predicted_nuclear_cytoplasmic_ratios = np.setdiff1d(possible_nuclear_cytoplasmic_ratios, nuclear_cytoplasmic_ratio_pred_list)
    print("Etichette non predette:", non_predicted_nuclear_cytoplasmic_ratios)

    print("\nchromatin_density: ")
    print(f'accuracy: {accuracy_score(chromatin_density_correct_list, chromatin_density_pred_list)}')
    print(f'precision: {precision_score(chromatin_density_correct_list, chromatin_density_pred_list, average="macro", zero_division=0)}')
    print(f'recall: {recall_score(chromatin_density_correct_list, chromatin_density_pred_list, average="macro")}')
    chromatin_density_f1 = f1_score(chromatin_density_correct_list, chromatin_density_pred_list, average="macro")
    print(f'f1 score: {chromatin_density_f1}')
    non_predicted_chromatin_densities = np.setdiff1d(possible_chromatin_densities, chromatin_density_pred_list)
    print("Etichette non predette:", non_predicted_chromatin_densities)

    print("\ncytoplasm_vacuole: ")
    print(f'accuracy: {accuracy_score(cytoplasm_vacuole_correct_list, cytoplasm_vacuole_pred_list)}')
    print(f'precision: {precision_score(cytoplasm_vacuole_correct_list, cytoplasm_vacuole_pred_list, average="macro", zero_division=0)}')
    print(f'recall: {recall_score(cytoplasm_vacuole_correct_list, cytoplasm_vacuole_pred_list, average="macro")}')
    cytoplasm_vacuole_f1 = f1_score(cytoplasm_vacuole_correct_list, cytoplasm_vacuole_pred_list, average="macro")
    print(f'f1 score: {cytoplasm_vacuole_f1}')
    non_predicted_cytoplasm_vacuoles = np.setdiff1d(possible_cytoplasm_vacuoles, cytoplasm_vacuole_pred_list)
    print("Etichette non predette:", non_predicted_cytoplasm_vacuoles)

    print("\ncytoplasm_texture: ")
    print(f'accuracy: {accuracy_score(cytoplasm_texture_correct_list, cytoplasm_texture_pred_list)}')
    print(f'precision: {precision_score(cytoplasm_texture_correct_list, cytoplasm_texture_pred_list, average="macro", zero_division=0)}')
    print(f'recall: {recall_score(cytoplasm_texture_correct_list, cytoplasm_texture_pred_list, average="macro")}')
    cytoplasm_texture_f1 = f1_score(cytoplasm_texture_correct_list, cytoplasm_texture_pred_list, average="macro")
    print(f'f1 score: {cytoplasm_texture_f1}')
    non_predicted_cytoplam_textures = np.setdiff1d(possible_cytoplasm_textures, cytoplasm_texture_pred_list)
    print("Etichette non predette:", non_predicted_cytoplam_textures)

    print("\ncytoplasm_colour: ")
    print(f'accuracy: {accuracy_score(cytoplasm_colour_correct_list, cytoplasm_colour_pred_list)}')
    print(f'precision: {precision_score(cytoplasm_colour_correct_list, cytoplasm_colour_pred_list, average="macro", zero_division=0)}')
    print(f'recall: {recall_score(cytoplasm_colour_correct_list, cytoplasm_colour_pred_list, average="macro")}')
    cytoplasm_colour_f1 = f1_score(cytoplasm_colour_correct_list, cytoplasm_colour_pred_list, average="macro")
    print(f'f1 score: {cytoplasm_colour_f1}')
    non_predicted_cytoplasm_colours = np.setdiff1d(possible_cytoplasm_colours, cytoplasm_colour_pred_list)
    print("Etichette non predette:", non_predicted_cytoplasm_colours)

    print("\ngranularity: ")
    print(f'accuracy: {accuracy_score(granularity_correct_list, granularity_pred_list)}')
    print(f'precision: {precision_score(granularity_correct_list, granularity_pred_list, average="macro", zero_division=0)}')
    print(f'recall: {recall_score(granularity_correct_list, granularity_pred_list, average="macro")}')
    granularity_f1 = f1_score(granularity_correct_list, granularity_pred_list, average="macro")
    print(f'f1 score: {granularity_f1}')
    non_predicted_granularities = np.setdiff1d(possible_granularities, granularity_pred_list)
    print("Etichette non predette:", non_predicted_granularities)

    print("\ngranule colour: ")
    print(f'accuracy: {accuracy_score(granule_colour_correct_list, granule_colour_pred_list)}')
    print(f'precision: {precision_score(granule_colour_correct_list, granule_colour_pred_list, average="macro", zero_division=0)}')
    print(f'recall: {recall_score(granule_colour_correct_list, granule_colour_pred_list, average="macro")}')
    granule_colour_f1 = f1_score(granule_colour_correct_list, granule_colour_pred_list, average="macro")
    print(f'f1 score: {granule_colour_f1}')
    non_predicted_granule_colours = np.setdiff1d(possible_granule_colours, granule_colour_pred_list)
    print("Etichette non predette:", non_predicted_granule_colours)

    print("\ngranule type: ")
    print(f'accuracy: {accuracy_score(granule_type_correct_list, granule_type_pred_list)}')
    print(f'precision: {precision_score(granule_type_correct_list, granule_type_pred_list, average="macro", zero_division=0)}')
    print(f'recall: {recall_score(granule_type_correct_list, granule_type_pred_list, average="macro")}')
    granule_type_f1 = f1_score(granule_type_correct_list, granule_type_pred_list, average="macro")
    print(f'f1 score: {granule_type_f1}')
    non_predicted_granule_types = np.setdiff1d(possible_granule_types, granule_type_pred_list)
    print("Etichette non predette:", non_predicted_granule_types)

    print("\naverage f1: ")
    print(f'{np.average([label_f1, cell_size_f1, cell_shape_f1, nucleus_shape_f1, nuclear_cytoplasmic_ratio_f1, chromatin_density_f1, cytoplasm_vacuole_f1, cytoplasm_texture_f1, cytoplasm_colour_f1, granularity_f1, granule_colour_f1, granule_type_f1])}')

def newdataframe():

    with open("/home/server/workspaces/Python/WBCLIP/newdataset/H_100X_C1/json_labels/train.json", "r", encoding="utf-8") as file:
        dataset = json.load(file)

    image_map = {img["id"]: img["file_name"] for img in dataset["images"]}

    records = []
    for ann in dataset["annotations"]:
        img_name = image_map.get(ann["image_id"], "unknown")  # Associare img_name all'image_id
        record = {"img_name": img_name, **ann}  # Aggiungere img_name e tutte le annotazioni
        records.append(record)

    df = pd.DataFrame(records)



    return df

def sostituisci_valori(df, colonna, mappatura):
    df[colonna] = df[colonna].map(mappatura)
    return df

def test3(modelname):

    df = newdataframe()
    #Get embeddings
    df['description'] = "void_description" #Necessario per build_loaders
    model, image_embeddings, img_names_list = inference.get_image_embeddings_cropped(df, modelname, CFG.image_path)

    tokenizer = BertTokenizer.from_pretrained(CFG.text_tokenizer)

    mappatura = {0: "small cell size", 
                 1: "medium cell size", 
                 2: "big cell size", 
                 3: "None", 
                 4: "None", 
                 5: "None",
                 6: "None"}
    
    df = sostituisci_valori(df, 'cell_size', mappatura)

    mappatura = {0: "regular nucleus shape", 
                 1: "irregular nucleus shape", 
                 2: "None", 
                 3: "None", 
                 4: "None", 
                 5: "None",
                 6: "None"}
    
    df = sostituisci_valori(df, 'nuclear_shape', mappatura)

    mappatura = {0: "open chromatin density", 
                 1: "coarse chromatin density", 
                 2: "None", 
                 3: "None", 
                 4: "None", 
                 5: "None",
                 6: "None"}
    
    df = sostituisci_valori(df, 'nuclear_chromatio', mappatura)

    mappatura = {0: "no cytoplasm vacuoles", 
                 1: "with cytoplasm vacuoles", 
                 2: "None", 
                 3: "None", 
                 4: "None", 
                 5: "None",
                 6: "None"}
    
    df = sostituisci_valori(df, 'cytoplasmic_vacuoles', mappatura)

    mappatura = {0: "light blue cytoplasm", 
                 1: "blue or purple blue cytoplasm", 
                 2: "None", 
                 3: "None", 
                 4: "None", 
                 5: "None",
                 6: "None"}
    
    df = sostituisci_valori(df, 'cytoplasmic_basophilia', mappatura)

    print(df)

    possible_labels = ["neutrophil", "myelocyte", "lymphocyte", "lymphoblast", "monoblast"]
    possible_cell_sizes = ["big cell size", "small cell size", "medium cell size"]
    possible_nucleus_shapes = ["regular nucleus shape", "irregular nucleus shape"]
    possible_chromatin_densities = ["coarse chromatin density", "open chromatin density"]
    possible_cytoplasm_vacuoles = ["with cytoplasm vacuoles", "no cytoplasm vacuoles"]
    possible_cytoplasm_basophilia = ["blue or purple blue cytoplasm", "light blue cytoplasm"]

    # Calculate embeddings of the bag of words
    word_embeddings_labels = []
    for word in possible_labels:
        encoded_word = tokenizer([word], truncation=True, max_length=512, padding="max_length", return_tensors="pt")
        with torch.no_grad():
            text_features = model.text_encoder(
                input_ids=encoded_word["input_ids"].to(CFG.device),
                attention_mask=encoded_word["attention_mask"].to(CFG.device)
            )
            text_embedding = model.text_projection(text_features)
            word_embeddings_labels.append(F.normalize(text_embedding, p=2, dim=-1))

    word_embeddings_labels = torch.cat(word_embeddings_labels, dim=0)  

    word_embeddings_cell_sizes = []
    for word in possible_cell_sizes:
        encoded_word = tokenizer([word], truncation=True, max_length=512, padding="max_length", return_tensors="pt")
        with torch.no_grad():
            text_features = model.text_encoder(
                input_ids=encoded_word["input_ids"].to(CFG.device),
                attention_mask=encoded_word["attention_mask"].to(CFG.device)
            )
            text_embedding = model.text_projection(text_features)
            word_embeddings_cell_sizes.append(F.normalize(text_embedding, p=2, dim=-1))

    word_embeddings_cell_sizes = torch.cat(word_embeddings_cell_sizes, dim=0) 

    word_embeddings_nucleus_shapes = []
    for word in possible_nucleus_shapes:
        encoded_word = tokenizer([word], truncation=True, max_length=512, padding="max_length", return_tensors="pt")
        with torch.no_grad():
            text_features = model.text_encoder(
                input_ids=encoded_word["input_ids"].to(CFG.device),
                attention_mask=encoded_word["attention_mask"].to(CFG.device)
            )
            text_embedding = model.text_projection(text_features)
            word_embeddings_nucleus_shapes.append(F.normalize(text_embedding, p=2, dim=-1))

    word_embeddings_nucleus_shapes = torch.cat(word_embeddings_nucleus_shapes, dim=0) 

    word_embeddings_chromatin_densities = []
    for word in possible_chromatin_densities:
        encoded_word = tokenizer([word], truncation=True, max_length=512, padding="max_length", return_tensors="pt")
        with torch.no_grad():
            text_features = model.text_encoder(
                input_ids=encoded_word["input_ids"].to(CFG.device),
                attention_mask=encoded_word["attention_mask"].to(CFG.device)
            )
            text_embedding = model.text_projection(text_features)
            word_embeddings_chromatin_densities.append(F.normalize(text_embedding, p=2, dim=-1))

    word_embeddings_chromatin_densities = torch.cat(word_embeddings_chromatin_densities, dim=0) 

    word_embeddings_cytoplasm_vacuoles = []
    for word in possible_cytoplasm_vacuoles:
        encoded_word = tokenizer([word], truncation=True, max_length=512, padding="max_length", return_tensors="pt")
        with torch.no_grad():
            text_features = model.text_encoder(
                input_ids=encoded_word["input_ids"].to(CFG.device),
                attention_mask=encoded_word["attention_mask"].to(CFG.device)
            )
            text_embedding = model.text_projection(text_features)
            word_embeddings_cytoplasm_vacuoles.append(F.normalize(text_embedding, p=2, dim=-1))

    word_embeddings_cytoplasm_vacuoles = torch.cat(word_embeddings_cytoplasm_vacuoles, dim=0)

    word_embeddings_cytoplasm_basophilia = []
    for word in possible_cytoplasm_basophilia:
        encoded_word = tokenizer([word], truncation=True, max_length=512, padding="max_length", return_tensors="pt")
        with torch.no_grad():
            text_features = model.text_encoder(
                input_ids=encoded_word["input_ids"].to(CFG.device),
                attention_mask=encoded_word["attention_mask"].to(CFG.device)
            )
            text_embedding = model.text_projection(text_features)
            word_embeddings_cytoplasm_basophilia.append(F.normalize(text_embedding, p=2, dim=-1))

    word_embeddings_cytoplasm_basophilia = torch.cat(word_embeddings_cytoplasm_basophilia, dim=0)

    label_correct_list = []
    label_pred_list = []

    cell_size_correct_list = []
    cell_size_pred_list = []

    nucleus_shape_correct_list = []
    nucleus_shape_pred_list = []

    chromatin_density_correct_list = []
    chromatin_density_pred_list = []

    cytoplasm_vacuole_correct_list = []
    cytoplasm_vacuole_pred_list = []

    cytoplasm_basophilia_correct_list = []
    cytoplasm_basophilia_pred_list = []

    for _, row in df.iterrows():
        unique_id = f"{row['img_name']}_{row['id']}"

        x, y, w, h = map(int, row['bbox'])

        if (w != 0 and h != 0):

            if row['category_name'] != "none":
                label_correct_list.append(row['category_name'])
                label_pred_list.append(inference.find_most_similar_embedding(unique_id, possible_labels, word_embeddings_labels, image_embeddings, img_names_list))

            if row['cell_size'] != "None":
                cell_size_correct_list.append(row['cell_size'])
                cell_size_pred_list.append(inference.find_most_similar_embedding(unique_id, possible_cell_sizes, word_embeddings_cell_sizes, image_embeddings, img_names_list))

            if row['nuclear_shape'] != "None":
                nucleus_shape_correct_list.append(row['nuclear_shape'])
                nucleus_shape_pred_list.append(inference.find_most_similar_embedding(unique_id, possible_nucleus_shapes, word_embeddings_nucleus_shapes, image_embeddings, img_names_list))

            if row['nuclear_chromatio'] != "None":
                chromatin_density_correct_list.append(row['nuclear_chromatio'])
                chromatin_density_pred_list.append(inference.find_most_similar_embedding(unique_id, possible_chromatin_densities, word_embeddings_chromatin_densities, image_embeddings, img_names_list))

            if row['cytoplasmic_vacuoles'] != "None":
                cytoplasm_vacuole_correct_list.append(row['cytoplasmic_vacuoles'])
                cytoplasm_vacuole_pred_list.append(inference.find_most_similar_embedding(unique_id, possible_cytoplasm_vacuoles, word_embeddings_cytoplasm_vacuoles, image_embeddings, img_names_list))

            if row['cytoplasmic_basophilia'] != "None":
                cytoplasm_basophilia_correct_list.append(row['cytoplasmic_basophilia'])
                cytoplasm_basophilia_pred_list.append(inference.find_most_similar_embedding(unique_id, possible_cytoplasm_basophilia, word_embeddings_cytoplasm_basophilia, image_embeddings, img_names_list))
            

    print("label: ")
    print(f'accuracy: {accuracy_score(label_correct_list, label_pred_list)}')
    print(f'precision: {precision_score(label_correct_list, label_pred_list, average="macro", zero_division=0)}')
    print(f'recall: {recall_score(label_correct_list, label_pred_list, average="macro")}')
    label_f1 = f1_score(label_correct_list, label_pred_list, average="macro")
    print(f'f1 score: {label_f1}')
    non_predicted_labels = np.setdiff1d(possible_labels, label_pred_list)
    print("Etichette non predette:", non_predicted_labels)

    print("\ncell_size: ")
    print(f'accuracy: {accuracy_score(cell_size_correct_list, cell_size_pred_list)}')
    print(f'precision: {precision_score(cell_size_correct_list, cell_size_pred_list, average="macro", zero_division=0)}')
    print(f'recall: {recall_score(cell_size_correct_list, cell_size_pred_list, average="macro")}')
    cell_size_f1 = f1_score(cell_size_correct_list, cell_size_pred_list, average="macro")
    print(f'f1 score: {cell_size_f1}')
    non_predicted_cell_sizes = np.setdiff1d(possible_cell_sizes, cell_size_pred_list)
    print("Etichette non predette:", non_predicted_cell_sizes)

    print("\nnucleus_shape: ")
    print(f'accuracy: {accuracy_score(nucleus_shape_correct_list, nucleus_shape_pred_list)}')
    print(f'precision: {precision_score(nucleus_shape_correct_list, nucleus_shape_pred_list, average="macro", zero_division=0)}')
    print(f'recall: {recall_score(nucleus_shape_correct_list, nucleus_shape_pred_list, average="macro")}')
    nucleus_shape_f1 = f1_score(nucleus_shape_correct_list,  nucleus_shape_pred_list, average="macro")
    print(f'f1 score: {nucleus_shape_f1}')
    non_predicted_nucleus_shapes = np.setdiff1d(possible_nucleus_shapes, nucleus_shape_pred_list)
    print("Etichette non predette:", non_predicted_nucleus_shapes)

    print("\nnuclear_chromatio: ")
    print(f'accuracy: {accuracy_score(chromatin_density_correct_list, chromatin_density_pred_list)}')
    print(f'precision: {precision_score(chromatin_density_correct_list, chromatin_density_pred_list, average="macro", zero_division=0)}')
    print(f'recall: {recall_score(chromatin_density_correct_list, chromatin_density_pred_list, average="macro")}')
    chromatin_density_f1 = f1_score(chromatin_density_correct_list, chromatin_density_pred_list, average="macro")
    print(f'f1 score: {chromatin_density_f1}')
    non_predicted_chromatin_densities = np.setdiff1d(possible_chromatin_densities, chromatin_density_pred_list)
    print("Etichette non predette:", non_predicted_chromatin_densities)

    print("\ncytoplasmic_vacuoles: ")
    print(f'accuracy: {accuracy_score(cytoplasm_vacuole_correct_list, cytoplasm_vacuole_pred_list)}')
    print(f'precision: {precision_score(cytoplasm_vacuole_correct_list, cytoplasm_vacuole_pred_list, average="macro", zero_division=0)}')
    print(f'recall: {recall_score(cytoplasm_vacuole_correct_list, cytoplasm_vacuole_pred_list, average="macro")}')
    cytoplasm_vacuole_f1 = f1_score(cytoplasm_vacuole_correct_list, cytoplasm_vacuole_pred_list, average="macro")
    print(f'f1 score: {cytoplasm_vacuole_f1}')
    non_predicted_cytoplasm_vacuoles = np.setdiff1d(possible_cytoplasm_vacuoles, cytoplasm_vacuole_pred_list)
    print("Etichette non predette:", non_predicted_cytoplasm_vacuoles)

    print("\ncytoplasmic_basophilia: ")
    print(f'accuracy: {accuracy_score(cytoplasm_basophilia_correct_list, cytoplasm_basophilia_pred_list)}')
    print(f'precision: {precision_score(cytoplasm_basophilia_correct_list, cytoplasm_basophilia_pred_list, average="macro", zero_division=0)}')
    print(f'recall: {recall_score(cytoplasm_basophilia_correct_list, cytoplasm_basophilia_pred_list, average="macro")}')
    cytoplasm_colour_f1 = f1_score(cytoplasm_basophilia_correct_list, cytoplasm_basophilia_pred_list, average="macro")
    print(f'f1 score: {cytoplasm_colour_f1}')
    non_predicted_cytoplasm_colours = np.setdiff1d(possible_cytoplasm_basophilia, cytoplasm_basophilia_pred_list)
    print("Etichette non predette:", non_predicted_cytoplasm_colours)

    print("\naverage f1: ")
    print(f'{np.average([label_f1, cell_size_f1, nucleus_shape_f1, chromatin_density_f1, cytoplasm_vacuole_f1, cytoplasm_colour_f1])}')


def max_tokens_in_captions(column_name="description", tokenizer_name="cambridgeltl/BioRedditBERT-uncased"):
    # Load CSV
    df = pd.read_csv("Dataset/captions.csv")
    
    # Check if column exists
    if column_name not in df.columns:
        raise ValueError(f"La colonna '{column_name}' non esiste nel file CSV.")
    
    # Load tokenizer
    tokenizer = BertTokenizer.from_pretrained(tokenizer_name)
    
    # Calculate the maximum of tokens encoded in the captions list
    token_counts = df[column_name].dropna().apply(lambda x: len(tokenizer.tokenize("Photo of a white blood cell - A small, round neutrophil characterized by its dense chromatin distribution, which is evident in the tightly packed and evenly distributed dark purple staining. The cytoplasm is predominantly light blue in color, appearing clear and free from any visible vacuoles. Granules within the cell are present but appear as small, pinkish structures, contributing to the overall granular appearance. The nucleus, which is unsegmented and appears as a broad band, is positioned centrally within the cell. The nuclear-cytoplasmic ratio is low due to the dense packing of chromatin and the small size of the cell. This neutrophil exhibits typical features of a mature granulocyte, with no observable abnormalities in its structure or function.")))
    
    # Return maximum
    max_tokens = token_counts.max()
    print(f"Il massimo numero di token in '{column_name}' è {max_tokens}")
    return max_tokens

def main():
    """ #Create loaders
    torch.cuda.empty_cache()
    train_df, valid_df = make_train_valid_dfs()
    tokenizer = BertTokenizer.from_pretrained(CFG.text_tokenizer)
    train_loader = build_loaders(train_df, tokenizer, mode="train")
    valid_loader = build_loaders(valid_df, tokenizer, mode="valid")

    #Load CLIP model
    model = CLIPModel().to(CFG.device)
    #model, _ = inference.get_image_embeddings(valid_df, "best.pt")
    
    #Train
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay
    )
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=CFG.patience, factor=CFG.factor
    )
    step = "epoch"

    best_loss = float('inf')
    for epoch in range(CFG.epochs):
        print(f"Epoch: {epoch + 1}")
        model.train()
        train_loss = train_epoch(model, train_loader, optimizer, lr_scheduler, step)
        model.eval()
        with torch.no_grad():
            valid_loss = valid_epoch(model, valid_loader)
        
        if valid_loss.avg < best_loss:
            best_loss = valid_loss.avg
            torch.save(model.state_dict(), "best.pt")
            print("Saved Best Model!") """
 
    test2("resnet50_bs256.pt")

if __name__ == "__main__":
    main()