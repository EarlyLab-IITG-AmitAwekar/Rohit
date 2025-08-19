import pickle
import gc
import time
import numpy as np
import os
import argparse
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from transformers import ViTImageProcessor, ViTForImageClassification, AutoConfig
from datasets import load_dataset
from torchvision.transforms import (
    CenterCrop,
    Compose,
    Normalize,
    Resize,
    ToTensor,
)
from PIL import Image as PILImage # For loading images within transformations

import warnings
warnings.filterwarnings("ignore")

# --- Configuration (Adjust if needed) ---
BATCH_SIZE = 16 # Adjust based on your GPU memory
# Hidden dimension will be dynamically loaded from model config
# Number of layers will be dynamically loaded from model config (input embedding + num_hidden_layers)

# --- 1. Custom ViT Model Class (Ensures hidden states output) ---
class ViTEmbeddingModelAllTokens(ViTForImageClassification):
    def __init__(self, config):
        super().__init__(config)
        # Ensure output_hidden_states is True in the config
        # When loaded from a checkpoint, it usually retains this if trained with it.
        config.output_hidden_states = True
        
    def forward(self, pixel_values, labels=None, attention_mask=None): # ViT takes pixel_values, add attention_mask if your data has it
        # The base ViTForImageClassification's forward method already returns
        # an object that includes 'hidden_states' if config.output_hidden_states is True.
        outputs = self.vit(
            pixel_values=pixel_values,
            output_attentions=self.config.output_attentions,
            output_hidden_states=self.config.output_hidden_states,
            return_dict=True,
        )

        # We return the full outputs object which contains hidden_states
        return outputs

# --- 2. Data Loader & Transform Setup (from your previous scripts) ---
def load_image_robust(example):
    """Robustly loads a PIL Image from an example, preferring 'image' key, falling back to 'image_path'."""
    if 'image' in example and isinstance(example['image'], PILImage.Image):
        return example['image']
    elif 'image_path' in example:
        return PILImage.open(example['image_path']).convert("RGB")
    else:
        raise ValueError("Example must contain 'image' (PIL Image) or 'image_path' (string).")

def apply_vit_transforms_for_all_tokens(examples, processor_size, image_mean, image_std):
    normalize = Normalize(mean=image_mean, std=image_std)
    
    transform_pipeline = Compose([
        Resize(processor_size),
        CenterCrop(processor_size), # For standard square input. Padding might be needed for non-square.
        ToTensor(),
        normalize,
    ])

    pixel_values_list = []
    # ViT usually doesn't have an explicit 'attention_mask' for patches unless using variable input sizes
    # or specific padding strategies. For fixed-size input from CenterCrop, the mask is usually all ones.
    # If your dataset's transformation pipeline introduces padding, you'd need to create a mask here.
    # For now, we assume all patches are "valid" after CenterCrop for fixed size.
    # If using dynamic padding, this part needs adjustment to generate a mask.

    for i in range(len(examples['image_path'])):
        image_pil = load_image_robust({'image_path': examples['image_path'][i]})
        pixel_values_list.append(transform_pipeline(image_pil))

    examples["pixel_values"] = pixel_values_list
    # For simplicity, we assume full image patches are always valid (no actual padding).
    # If you have variable image sizes and padding, you'd need to generate an attention mask here.
    # For a standard ViT, after resizing and center cropping to a fixed size (e.g., 224x224),
    # all patch tokens (plus CLS) are typically considered 'valid'.
    # A simple all-ones mask for the sequence length might be generated if needed, but not common for fixed-size ViT inputs.
    return examples

def collate_fn_vit_all_tokens(examples):
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    labels = torch.tensor([example["label"] for example in examples])
    
    # For ViT, if input images are fixed size (e.g., 224x224), the sequence length is constant.
    # (1 CLS token + num_patches). For 224x224 with 16x16 patches, num_patches = (224/16)^2 = 14*14 = 196.
    # So sequence_length = 1 + 196 = 197.
    # The attention mask would typically be all ones if no padding is applied.
    
    # If you have variable size inputs with padding, you'd generate the attention mask here.
    # For now, assume a full mask for all tokens.
    # The model's outputs.hidden_states[0].shape will be (batch_size, sequence_length, hidden_size)
    # We will derive the sequence_length from the first hidden state's shape.
    
    return {"pixel_values": pixel_values, "labels": labels}

# --- 3. Generate Embeddings (Adapted for ViT All Tokens) ---
def generate_vit_all_tokens_similarity(model, dataloader, device, num_layers, hidden_dim, patch_size):
    model.eval() # Set model to evaluation mode
    
    # The total number of layers for ViT is input_embedding_layer + num_transformer_layers
    # num_layers refers to config.num_hidden_layers (e.g., 12 for ViT-large)
    # So total_layers_with_embedding = 1 (input embedding) + num_layers
    total_layers_with_embedding = num_layers + 1 
    
    cos_sim_matrix_sum = torch.zeros((total_layers_with_embedding, total_layers_with_embedding), device=device)
    total_valid_tokens_processed = 0 # Accumulate count of all valid patches across batches

    print("Generating layer-wise patch token cosine similarity matrix for ViT...")

    for batch_idx, batch in enumerate(tqdm(dataloader, ncols=100)):
        
        pixel_values = batch['pixel_values'].to(device, dtype=torch.float)
        
        with torch.no_grad():
            outputs = model(pixel_values=pixel_values) # Get hidden states from ViT model

        if not hasattr(outputs, 'hidden_states') or outputs.hidden_states is None:
            raise ValueError("Model outputs do not contain 'hidden_states'. "
                             "Ensure config.output_hidden_states is True when loading/initializing the model.")
        
        # outputs.hidden_states: Tuple of (total_layers_with_embedding,) tensors
        # Each tensor shape: (batch_size, sequence_length, hidden_dim)
        # sequence_length = 1 (CLS) + num_patches (e.g., 196 for 224x224 input, 16x16 patch)
        
        # Stack all hidden states: (total_layers_with_embedding, batch_size, sequence_length, hidden_dim)
        stacked_hidden_states = torch.stack(outputs.hidden_states, dim=0)

        # Permute to: (batch_size, sequence_length, total_layers_with_embedding, hidden_dim)
        hidden_states_per_token = stacked_hidden_states.permute(1, 2, 0, 3)

        # Flatten to: (batch_size * sequence_length, total_layers_with_embedding, hidden_dim)
        # This treats each (CLS or patch) token as an individual entity with its 13 layer representations
        flat_hidden_states = hidden_states_per_token.reshape(-1, total_layers_with_embedding, hidden_dim)

        # For fixed-size ViT inputs (e.g., 224x224) processed by CenterCrop,
        # all sequence tokens (CLS + patches) are usually considered 'valid'.
        # If your transformation pipeline introduces padding, you'd generate a mask and filter here.
        # For this common ViT setup, 'valid_tokens' is simply 'flat_hidden_states'.
        # Assuming no padding for simplicity in fixed-size ViT inputs:
        valid_tokens = flat_hidden_states # shape: (num_total_tokens_in_batch, 13, 1024)
        
        # Calculate number of valid tokens in this batch
        num_valid_tokens_in_batch = valid_tokens.shape[0]
        if num_valid_tokens_in_batch == 0: # Skip if no valid tokens (e.g., empty batch after filtering)
            continue
            
        # Normalize the vectors: (num_valid_tokens, total_layers_with_embedding, 1)
        norms = torch.norm(valid_tokens, dim=2, keepdim=True)
        normalized_tokens = valid_tokens / (norms + 1e-8)

        # Compute cosine similarities: (num_valid_tokens, total_layers_with_embedding, total_layers_with_embedding)
        # This gives a similarity matrix for *each* valid token/patch
        cos_sim_matrix_per_token = torch.bmm(normalized_tokens, normalized_tokens.transpose(1, 2))

        # Average over all valid tokens in the current batch: (total_layers_with_embedding, total_layers_with_embedding)
        avg_cos_sim_matrix_batch = torch.mean(cos_sim_matrix_per_token, dim=0)

        cos_sim_matrix_sum += avg_cos_sim_matrix_batch
        total_valid_tokens_processed += num_valid_tokens_in_batch # Accumulate count of valid tokens
        
        # Optional: Print progress
        # if batch_idx % 10 == 0:
        #    print(f"Processed {batch_idx+1} batches. Total valid tokens so far: {total_valid_tokens_processed}")

    if total_valid_tokens_processed == 0:
        print("No valid tokens processed. Ensure dataloader is not empty and inputs are valid.")
        return torch.zeros((total_layers_with_embedding, total_layers_with_embedding)) # Return empty matrix if no data

    # The averaging here should be by the number of batches processed if we sum averaged matrices.
    # If we sum *all* individual token matrices, then divide by total_valid_tokens_processed.
    # The current implementation sums batch-averaged matrices, so it should be divided by total batches.
    # Let's use `len(dataloader)` to be consistent with averaging `avg_cos_sim_matrix_batch`
    overall_avg_cos_sim_matrix = cos_sim_matrix_sum / len(dataloader) 
    
    return overall_avg_cos_sim_matrix

# --- 4. Main Execution Function ---
def main():
    gc.collect()
    torch.cuda.empty_cache()
    start_time = time.time()

    input_model_path = "vit-base-patch16-224/checkpoint-1830"
    dataset_path = "taufiktrf/AQUA20"
    split = "train"

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load the entire DatasetDict from disk
    dataset_dict = load_dataset(dataset_path)
    data_to_analyze = dataset_dict[split] 
    print(f'Using {split} dataset, length: {len(data_to_analyze)}')

    # Load the processor
    processor = ViTImageProcessor.from_pretrained(input_model_path)
    print("Loaded ViTImageProcessor from:", input_model_path)

    # Load the trained ViT model
    config = AutoConfig.from_pretrained(input_model_path)
    config.output_hidden_states = True # Ensure this is TRUE for hidden state extraction
    
    model = ViTEmbeddingModelAllTokens.from_pretrained(input_model_path, config=config)
    model.to(device)
    print("Loaded ViT model from:", input_model_path)
    
    # Get model specifics for calculations
    hidden_dim = model.config.hidden_size
    num_transformer_layers = model.config.num_hidden_layers
    patch_size = model.config.patch_size # Assuming square patches, takes first dim
    
    print(f"Model Hidden Dimension: {hidden_dim}")
    print(f"Number of Transformer Layers: {num_transformer_layers}")
    print(f"Patch Size: {patch_size}")

    # Get processor settings for transformations
    image_mean, image_std = processor.image_mean, processor.image_std
    processor_size = processor.size["height"] # Assuming square input size

    # Apply the ViT-specific transformations to the dataset
    print("Applying image transformations to the dataset...")
    data_to_analyze.set_transform(
        lambda examples: apply_vit_transforms_for_all_tokens(examples, processor_size, image_mean, image_std)
    )
    print("Transformations applied.")

    # Create DataLoader
    dataloader = DataLoader(data_to_analyze, shuffle=False, batch_size=BATCH_SIZE, collate_fn=collate_fn_vit_all_tokens)
    print(f"Created DataLoader with batch size: {BATCH_SIZE}")

    # Generate the average cosine similarity matrix
    avg_cos_sim_matrix_tensor = generate_vit_all_tokens_similarity(
        model, 
        dataloader, 
        device, 
        num_transformer_layers, # pass num_hidden_layers from config
        hidden_dim, 
        patch_size[0] if isinstance(patch_size, (list, tuple)) else patch_size # handle patch_size format
    )

    # Convert to NumPy and save
    avg_cos_sim_matrix_np = np.round(avg_cos_sim_matrix_tensor.cpu().numpy(), 4)

    output_pkl_path = f"vit_all_tokens_avg_cosine_sim_matrix_{split}.pkl"
    with open(output_pkl_path, "wb") as f:
        pickle.dump(avg_cos_sim_matrix_np, f)
    print(f"\nAverage cosine similarity matrix (all tokens) saved to: {output_pkl_path}")

    print("\n--- Average Cosine Similarity Matrix (ViT All Tokens) ---")
    print(avg_cos_sim_matrix_np)
    print("---------------------------------------------------------")

    end_time = time.time()
    total_time = end_time - start_time
    print(f"\nTotal execution time: {total_time:.2f} seconds")

if __name__ == '__main__':
    main()