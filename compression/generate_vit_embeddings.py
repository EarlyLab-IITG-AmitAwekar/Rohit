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
from transformers import ViTImageProcessor, ViTForImageClassification, AutoConfig # Import ViT specific models
from torchvision.transforms import (
    CenterCrop,
    Compose,
    Normalize,
    Resize,
    ToTensor,
)
from PIL import Image as PILImage # For loading images within transformations
from datasets import load_from_disk

import warnings
warnings.filterwarnings("ignore")

# --- Configuration (Adjust if needed) ---
MAX_LEN = 512 # Not directly used for ViT images, but kept for consistency if other args are added
BATCH_SIZE = 32 # Adjust based on your GPU memory

# 1. Custom ViT Model Class (Ensures hidden states output) ---
class ViTEmbeddingModel(ViTForImageClassification): # Inherit from your trained model type
    def __init__(self, config):
        super().__init__(config)
        
        config.output_hidden_states = True
        
    def forward(self, pixel_values, labels=None): # ViT takes pixel_values
        # The base ViTForImageClassification's forward method already returns
        # an object that includes 'hidden_states' if config.output_hidden_states is True.
        # We need to make sure we get those.
        outputs = self.vit(
            pixel_values=pixel_values,
            output_attentions=self.config.output_attentions,
            output_hidden_states=self.config.output_hidden_states,
            return_dict=True,
        )

        # The class token is usually the first token's embedding (index 0) in each layer's output
        # outputs.hidden_states contains 25 tensors:
        # [0] = embedding layer output (input embeddings + class token)
        # [1-24] = 24 transformer layer outputs
        
        # We want the hidden states, not the logits for classification here.
        return outputs # Return the full outputs object

# 2. Data Loader & Transform Setup (from your previous scripts) ---
# Helper function to load image from file path (if needed by your dataset structure)
def load_image(example):
    # This function is used by the initial Dataset creation, but after
    # set_transform, the images are loaded and processed on-the-fly.
    # We ensure it's robust by loading from path if 'image' key is not a PIL object.
    if 'image' in example and isinstance(example['image'], PILImage.Image):
        return example['image']
    elif 'image_path' in example:
        return PILImage.open(example['image_path']).convert("RGB")
    else:
        raise ValueError("Example must contain 'image' (PIL Image) or 'image_path' (string).")

# Modified apply_transforms for ViT
def apply_vit_transforms(examples, processor_size, image_mean, image_std):
    normalize = Normalize(mean=image_mean, std=image_std)
    
    # We will use the 'test_transforms' logic for consistent embedding generation
    # as augmentations are not desired for consistent embeddings.
    transform_pipeline = Compose([
        Resize(processor_size),
        CenterCrop(processor_size),
        ToTensor(),
        normalize,
    ])

    pixel_values_list = []
    for i in range(len(examples['image_path'])): # Iterate using 'image_path' as the reliable source
        image_pil = load_image({'image_path': examples['image_path'][i]}) # Load image robustly
        pixel_values_list.append(transform_pipeline(image_pil))

    examples["pixel_values"] = pixel_values_list
    return examples

def collate_fn_vit(examples):
    # Stacks the pixel values of all examples into a single tensor and collects labels into a tensor
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    labels = torch.tensor([example["label"] for example in examples])
    return {"pixel_values": pixel_values, "labels": labels}

# 3. Generate Embeddings (Adapted for ViT) ---
def generate_vit_layer_similarity(model, dataloader, device):
    model.eval() # Set model to evaluation mode
    
    cos_sim_matrix_sum = torch.zeros((25, 25), device=device) # 25 layers (input + 24 transformers)
    total_batches = 0

    print("Generating layer-wise CLS token cosine similarity matrix for ViT...")

    for batch_idx, batch in enumerate(tqdm(dataloader, ncols=100)):
        
        pixel_values = batch['pixel_values'].to(device, dtype=torch.float)
        # labels = batch['labels'].to(device, dtype=torch.long) # Labels not strictly needed for embedding generation

        with torch.no_grad():
            outputs = model(pixel_values=pixel_values) # Pass pixel_values to ViT model

        # Ensure 'hidden_states' are present in the outputs
        if not hasattr(outputs, 'hidden_states') or outputs.hidden_states is None:
            raise ValueError("Model outputs do not contain 'hidden_states'. "
                             "Ensure config.output_hidden_states is True when loading/initializing the model.")
        
        # Extract class token (index 0) from each layer's hidden states
        # outputs.hidden_states is a tuple of tensors, one for each layer
        # Each tensor is of shape (batch_size, sequence_length, hidden_size)
        # For ViT, sequence_length is 1 (class token) + num_patches
        
        cls_per_layer = [layer[:, 0, :] for layer in outputs.hidden_states] # (batch_size, hidden_dim) per layer
        print(f"DEBUG: Shape of outputs.hidden_states[0] (e.g., first layer output): {outputs.hidden_states[0].shape}")
        print(f"DEBUG: Number of layers (len(outputs.hidden_states)): {len(outputs.hidden_states)}")
    
        
        # Stack them into shape (num_layers, batch_size, hidden_dim)
        cls_tensor = torch.stack(cls_per_layer) # Shape: (25, BATCH_SIZE, HIDDEN_DIM)
        print(f"DEBUG: Shape of cls_tensor (after stacking CLS tokens per layer): {cls_tensor.shape}")
        
        # Reshape the tensor to make it suitable for batch-wise operations for cosine similarity
        # We need (batch_size, num_layers, hidden_dim)
        input_tensor_reshaped = cls_tensor.transpose(0, 1) # Shape: (BATCH_SIZE, 25, HIDDEN_DIM)
        print(f"DEBUG: Shape of input_tensor_reshaped (after transpose 0,1): {input_tensor_reshaped.shape}")


        # Calculate the norms of each vector (class token embedding for each layer)
        # dim=2: norm over the hidden_dim
        # keepdim=True: maintains the dimension for broadcasting
        norms = torch.norm(input_tensor_reshaped, dim=2, keepdim=True) # Shape: (BATCH_SIZE, 25, 1)

        # Normalize the tensor by dividing each vector by its norm
        normalized_tensor = input_tensor_reshaped / (norms + 1e-8) # Add small epsilon for stability
        print(f"Shape of normalized_tensor: {normalized_tensor.shape}")
        print(f"Shape of normalized_tensor.transpose(1, 2): {normalized_tensor.transpose(1, 2).shape}")

        
        # Calculate cosine similarity between each pair of layers
        # torch.bmm performs batched matrix multiplication
        # (BATCH_SIZE, 25, HIDDEN_DIM) @ (BATCH_SIZE, HIDDEN_DIM, 25) -> (BATCH_SIZE, 25, 25)
        cos_sim_matrix = torch.bmm(normalized_tensor, normalized_tensor.transpose(1, 2))
        print(f"DEBUG: Shape of cos_sim_matrix (after bmm): {cos_sim_matrix.shape}") # Expected: (BATCH_SIZE, 13, 13)


        # Average the cosine similarity matrices across the batch
        avg_cos_sim_matrix_batch = torch.mean(cos_sim_matrix, dim=0) # Shape: (25, 25)
        print(f"DEBUG: Shape of avg_cos_sim_matrix_batch (before addition): {avg_cos_sim_matrix_batch.shape}") # Expected: (25, 25)


        cos_sim_matrix_sum += avg_cos_sim_matrix_batch
        total_batches += 1
        print(f"DEBUG: Processed batch {total_batches}") # Confirm batches are being processed

        
        # Optional: Print progress
        # if batch_idx % 10 == 0:
        #    print(f"Processed {batch_idx+1} batches. Current avg sim matrix for batch:\n", avg_cos_sim_matrix_batch)


    if total_batches == 0:
        print("No batches processed. Ensure dataloader is not empty.")
        return torch.zeros((25, 25)) # Return empty matrix if no data

    overall_avg_cos_sim_matrix = cos_sim_matrix_sum / total_batches
    return overall_avg_cos_sim_matrix

# 4. Main Execution Function ---
def main():
    gc.collect()
    torch.cuda.empty_cache()
    start_time = time.time()

    input_model_path = './output-models/checkpoint-614/'
    dataset_path = './underwater-image/hf_dataset/'

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load the entire DatasetDict from disk
    dataset_dict = load_from_disk(dataset_path)
    # We typically analyze on the training or validation set. Let's use 'train' for now.
    # You can change to 'val' or 'test' as needed.
    data_to_analyze = dataset_dict['train'] 
    print(f'Dataset len: {len(data_to_analyze)}')

    # Load the processor (tokenizer for text, image processor for images)
    processor = ViTImageProcessor.from_pretrained(input_model_path)
    print("Loaded ViTImageProcessor from:", input_model_path)

    # Load the trained ViT model
    # We are loading ViTForImageClassification directly
    # Ensure config.output_hidden_states is True when loaded, or set it via config object
    config = AutoConfig.from_pretrained(input_model_path)
    config.output_hidden_states = True # Explicitly ensure this for extraction
    
    model = ViTEmbeddingModel.from_pretrained(input_model_path, config=config)
    model.to(device)
    print("Loaded ViT model from:", input_model_path)
    print(f"Model config hidden size: {model.config.hidden_size}") # THIS IS KEY!
    
    # Get processor settings for transformations
    image_mean, image_std = processor.image_mean, processor.image_std
    processor_size = processor.size["height"]

    # Apply the ViT-specific transformations to the dataset
    print("Applying image transformations to the dataset...")
    data_to_analyze.set_transform(
        lambda examples: apply_vit_transforms(examples, processor_size, image_mean, image_std)
    )
    print("Transformations applied.")

    # Create DataLoader
    dataloader = DataLoader(data_to_analyze, shuffle=False, batch_size=BATCH_SIZE, collate_fn=collate_fn_vit)
    print(f"Created DataLoader with batch size: {BATCH_SIZE}")

    # Generate the average cosine similarity matrix
    avg_cos_sim_matrix_tensor = generate_vit_layer_similarity(model, dataloader, device)

    # Convert to NumPy and save
    avg_cos_sim_matrix_np = np.round(avg_cos_sim_matrix_tensor.cpu().numpy(), 4) # Round to 4 decimals for clarity

    output_pkl_path = "vit_avg_cosine_sim_matrix.pkl"
    with open(output_pkl_path, "wb") as f:
        pickle.dump(avg_cos_sim_matrix_np, f)
    print(f"\nAverage cosine similarity matrix saved to: {output_pkl_path}")

    print("\n--- Average Cosine Similarity Matrix (ViT Class Tokens) ---")
    print(avg_cos_sim_matrix_np)
    print("---------------------------------------------------------")

    end_time = time.time()
    total_time = end_time - start_time
    print(f"\nTotal execution time: {total_time:.2f} seconds")

if __name__ == '__main__':
    main()