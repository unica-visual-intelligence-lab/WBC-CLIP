import torch

debug = False
#Adjust the image paths of the training and testing image folders
#Uncomment the path whether you're trying to train or test the model
image_path = "/home/server/workspaces/Python/WBCLIP/Dataset/Images" #Train, WBCAtt
#image_path = "/home/server/workspaces/Python/WBCLIP/newdataset/H_100X_C1/Images/train" #Test, LeukemiaAttri
captions_path = "/home/server/workspaces/Python/WBCLIP/Dataset"
batch_size = 128
num_workers = 4
lr = 5e-5
weight_decay = 1e-6
patience = 1
factor = 0.5
epochs = 10
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_name = 'resnet50'
image_embedding = 2048
text_encoder_model = "cambridgeltl/BioRedditBERT-uncased"
text_embedding = 768
text_tokenizer = "cambridgeltl/BioRedditBERT-uncased"
max_length = 200

pretrained = True # for both image encoder and text encoder
trainable = True # for both image encoder and text encoder
temperature = 1.0

# image size
size = 224

# for projection head; used for both image and text encoders
num_projection_layers = 1
projection_dim = 256 
dropout = 0.1