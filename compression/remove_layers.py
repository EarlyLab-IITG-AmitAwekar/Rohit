import argparse
import numpy as np
import torch
from sklearn.model_selection import train_test_split
import gc
import numpy as np
import torch.optim as optim
import torch.nn as nn
import string
from transformers import ViTForImageClassification
import pandas as pd
from torch.utils.data import TensorDataset, DataLoader, Dataset
import random
import os
import time
from torch import optim
from safetensors.torch import load_file,save_file
from torch.nn.functional import cosine_similarity
import pickle
import seaborn as sns
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


pickle_file = open('vit_all_tokens_avg_cosine_sim_matrix_train.pkl', 'rb')
avg_hidden_state_outputs = pickle.load(pickle_file)

data = avg_hidden_state_outputs

annot = True

# x_axis_labels = ['embed','enc1','enc2','enc3','enc4', 'enc5', 'enc6', 'enc7', 'enc8', 'enc9', 'enc10', 'enc11', 'enc12']
# y_axis_labels = ['embed','enc1','enc2','enc3','enc4', 'enc5', 'enc6', 'enc7', 'enc8', 'enc9', 'enc10', 'enc11', 'enc12']

# # Create a heatmap using Seaborn
# sns.heatmap(data, annot=annot, xticklabels=x_axis_labels, yticklabels=y_axis_labels)  # You can choose different colormaps

# plt.savefig("simi-matrix-ner.png", dpi=300, bbox_inches='tight')  # Save as PNG with high resolution

# #plt.show()


thres = 0.8 - 0.01
ind_layer_to_del = set()  # Store indices of layers to delete.

# Loop over each layer 'i'
for i in range(1, len(avg_hidden_state_outputs)):
    # Skip if the layer is already marked for deletion.
    if i in ind_layer_to_del:
        continue

    # Compare layer 'i' with all subsequent layers 'k'
    for k in range(i + 1, len(avg_hidden_state_outputs)):
        if k in ind_layer_to_del:  # Skip deleted layers.
            continue

        # If similarity is above trehshold, mark 'k' for deletion.
        if avg_hidden_state_outputs[i][k] >= thres:
            ind_layer_to_del.add(k)  # Mark layer 'k' for deletion.
            # print(avg_hidden_state_outputs[i][k])

# Print the sorted list of deleted layers.
print("Layers to delete:", sorted(ind_layer_to_del))

# ind_layer_to_del = [i-1 for i in ind_layer_to_del]

# print("Index of Layers to delete:", sorted(ind_layer_to_del))

'''
Sample output:

0.9
0.91
0.9
Layers to delete: [2, 4, 6]
Index of Layers to delete: [1, 3, 5]
'''

model_name = 'vit-base-patch16-224/checkpoint-1830'
model = ViTForImageClassification.from_pretrained(model_name).to(device)

enc = model.vit.encoder.layer
enc_list = list(enc)

for i in sorted(ind_layer_to_del, reverse=True):
    del enc_list[i]

#enc_list = enc_list[:4]
new_enc = nn.ModuleList(enc_list)
model.vit.encoder.layer = new_enc
model.vit.config.num_hidden_layers -= len(ind_layer_to_del)

model.save_pretrained('compressed-models/vit-base-patch16-224/')
