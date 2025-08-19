import argparse
import numpy as np
import torch
from sklearn.model_selection import train_test_split
import gc
import numpy as np
import torch.optim as optim
import torch.nn as nn
import string
from transformers import DistilBertTokenizer, DistilBertModel, DistilBertConfig, BertTokenizer, BertModel, AutoTokenizer, AutoModelForTokenClassification
import pandas as pd
#from torch.utils.data import TensorDataset, DataLoader, Dataset
from torch.utils.data import Dataset as TorchDataset, DataLoader
from datasets import Dataset as HFDataset, DatasetDict

import random
import os
import time
from torch import optim
from safetensors.torch import load_file,save_file
from sklearn.metrics.pairwise import cosine_similarity
import pickle


#from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer, AutoModelForTokenClassification, DataCollatorForTokenClassification, TrainingArguments, Trainer,BertConfig,BertModel,DistilBertTokenizer,DistilBertModel,DistilBertConfig, AutoModel, AutoConfig
import torch
import numpy as np
import evaluate
import torch.nn as nn
import time

train_start_time = 0
train_end_time = 0
test_start_time = 0
test_end_time = 0

# Function to read NER data from CoNLL format files
def read_ner_data(file_path):
    tokens_list = []
    ner_tags_list = []
    with open(file_path, 'r', encoding='utf-8') as f:
        tokens = []
        ner_tags = []
        for line in f:
            line = line.strip()
            if line == '':
                if tokens:
                    tokens_list.append(tokens)
                    ner_tags_list.append(ner_tags)
                    tokens = []
                    ner_tags = []
            else:
                splits = line.split()
                if len(splits) >= 2:
                    token = splits[0]
                    ner_tag = splits[-1]
                    tokens.append(token)
                    ner_tags.append(ner_tag)
        if tokens:
            tokens_list.append(tokens)
            ner_tags_list.append(ner_tags)
    return {'tokens': tokens_list, 'ner_tags': ner_tags_list}

# Load data from local files
train_data = read_ner_data('../german_pos_dataset/train.txt')
validation_data = read_ner_data('../german_pos_dataset/dev.txt')
test_data = read_ner_data('../german_pos_dataset/test.txt')
#adapter_saved_model_loc ='/home/gpuuser1/gpuuser1_a/rohit/improving_perf_of_comp_models/distil_bert/distil-bert-adapter-pretraining/checkpoints_win_3_pos/best/best_model.pt'
model_location='../results_POS_train_bert_base/best_model_POS'
# Create datasets
train_dataset = HFDataset.from_dict(train_data)
validation_dataset = HFDataset.from_dict(validation_data)
test_dataset = HFDataset.from_dict(test_data)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Create a DatasetDict
dataset = DatasetDict({
    'train': train_dataset,
    'validation': validation_dataset,
    'test': test_dataset
})

print("\n------Dataset loaded from local files------\n")

# Build label mappings
labels = set()
for split in ['train', 'validation', 'test']:
    for ner_tags in dataset[split]['ner_tags']:
        labels.update(ner_tags)

label_names = sorted(list(labels))
label2id = {label: idx for idx, label in enumerate(label_names)}
id2label = {idx: label for idx, label in enumerate(label_names)}

# Map labels to IDs
def encode_labels(example):
    example['ner_tags'] = [label2id[label] for label in example['ner_tags']]
    return example

dataset = dataset.map(encode_labels)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_location, add_prefix_space=True)
print("\n------Tokenizer loaded------\n")

# Tokenize dataset and align labels
def tokenize_and_align_labels(examples):
    tokenized_inputs = tokenizer(examples['tokens'], truncation=True, is_split_into_words=True)
    labels = []
    for i, label in enumerate(examples['ner_tags']):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        label_ids = []
        previous_word_idx = None
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)  # Padding or special tokens
            elif word_idx != previous_word_idx:
                label_ids.append(label[word_idx])  # First subword gets the label
            else:
                label_ids.append(-100)  # Other subwords get -100
            previous_word_idx = word_idx
        labels.append(label_ids)
    tokenized_inputs['labels'] = labels
    return tokenized_inputs

tokenized_dataset = dataset.map(tokenize_and_align_labels, batched=True)
print("\n------Tokenization and label alignment done------\n")


# Load model
model = AutoModelForTokenClassification.from_pretrained(model_location, num_labels=len(label_names))

model.config.id2label = id2label
model.config.label2id = label2id

model.to(device)

print(model)




file_path = '../german_pos_dataset/test_text_cobined.txt'
BATCH_SIZE = 32
num_epochs = 1

train_start_time = 0
train_end_time = 0

class SentenceDataset(TorchDataset):
    def __init__(self, sentences):
        self.sentences = sentences

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self.sentences[i] for i in idx]
        return self.sentences[idx]

def collate_fn(batch):
    return batch

with open(file_path, 'r') as file:
    file_content = file.read()

file_content = file_content.split('\n')

print("Number of sentences ", len(file_content))

def filter_sentences(sentences):
    return [sentence for sentence in sentences if sentence.strip()]

sentences = filter_sentences(file_content)

print('total data sample ', len(sentences))

train_dataset_2 = SentenceDataset(sentences)
train_dataloader = DataLoader(train_dataset_2, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)


#model = AutoModelForTokenClassification.from_pretrained('').to(device)
#tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased', add_prefix_space=True)

print('number of train samples ', len(sentences))

train_start_time = time.time()
cos_sim_matrix_sum = torch.zeros((13, 13), device=device)
for epoch in range(num_epochs):
    print("-" * 100)
    print('EPOCH NUMBER ', epoch)
    model.eval()
    cnt = 0  # Total number of valid tokens
    batch_counter = 0
    total_batches = len(train_dataloader)  # Total number of batches
    print(total_batches)
    layer_count = 13 
    hidden_state_dim = 768
    similarity_matrix = np.zeros((layer_count, layer_count), dtype=float)
    
    print('forward pass')

    for idx, batch in enumerate(train_dataloader):
        batch_counter += 1  # Increment the batch counter

        print(batch_counter)

        # Tokenize the batch
        inputs = tokenizer(batch, return_tensors='pt', padding='max_length', truncation=True, max_length=512).to(device)

        # Extract the attention mask (which will be used to filter out padding tokens)
        mask = inputs['attention_mask']

        # Forward pass through the model
        with torch.no_grad():
            outputs = model.bert(**inputs, output_hidden_states=True)  # Get the hidden states from the BERT model
            hidden_states = outputs.hidden_states  # Tuple of hidden states for all layers
            #print(type(hidden_states))

        # hidden_states: Tuple of (13,) tensors of shape (batch_size, seq_len, 768)
        # Stack to shape (13, batch_size, seq_len, 768)
        stacked_hidden_states = torch.stack(hidden_states, dim=0)

        # Transpose to shape (batch_size, seq_len, 13, 768)
        hidden_states_per_token = stacked_hidden_states.permute(1, 2, 0, 3)

        # Flatten: (batch_size * seq_len, 13, 768)
        flat_hidden_states = hidden_states_per_token.reshape(-1, layer_count, hidden_state_dim)

        # Also flatten the mask to shape: (batch_size * seq_len)
        flat_mask = mask.reshape(-1)

        # Filter only non-padding tokens (mask == 1)
        valid_tokens = flat_hidden_states[flat_mask == 1]  # shape: (num_valid_tokens, 13, 768)

        # Normalize the vectors
        norms = torch.norm(valid_tokens, dim=2, keepdim=True)  # (num_valid_tokens, 13, 1)
        normalized_tokens = valid_tokens / norms

        # Compute cosine similarities: (num_valid_tokens, 13, 13)
        cos_sim_matrix_tokens = torch.bmm(normalized_tokens, normalized_tokens.transpose(1, 2))

        # Average over all valid tokens
        avg_cos_sim_matrix_batch = torch.mean(cos_sim_matrix_tokens, dim=0)  # (13, 13)

        cos_sim_matrix_sum += avg_cos_sim_matrix_batch

        #print(cos_sim_matrix)


overall_avg_cos_sim_matrix = cos_sim_matrix_sum / batch_counter

print(batch_counter)
#print(overall_avg_cos_sim_matrix)

avg_cos_sim_matrix = np.round(overall_avg_cos_sim_matrix.cpu().numpy(), 2)

print(avg_cos_sim_matrix)

with open('./sim_mat_all_batches.pkl', 'wb') as f:
    pickle.dump(avg_cos_sim_matrix, f)
        
train_end_time = time.time()
train_time = train_end_time - train_start_time

print("Training complete!")
print(f"Training time: {train_time:.2f} seconds")
