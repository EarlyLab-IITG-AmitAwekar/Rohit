import pickle
import gc
import time
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torch.utils.data import DataLoader
from transformers import ViTImageProcessor, ViTForImageClassification, AutoConfig
# Import load_dataset from the correct module
from datasets import load_dataset, DatasetDict # Ensure DatasetDict is also imported if used

from torchvision.transforms import (
    CenterCrop,
    Compose,
    Normalize,
    Resize,
    ToTensor,
)
from PIL import Image as PILImage # For type checking if image is already PIL

import warnings
warnings.filterwarnings("ignore")

# --- Configuration (Adjust if needed) ---
BATCH_SIZE = 32 # Adjust based on your GPU memory
# Hidden dimension will be dynamically loaded from model config
# Number of layers will be dynamically loaded from model config (input embedding + num_hidden_layers)

# --- 1. Custom ViT Model Class (Ensures hidden states output) ---
class ViTEmbeddingModelAllTokens(ViTForImageClassification):
    def __init__(self, config):
        super().__init__(config)
        # Ensure output_hidden_states is True in the config
        config.output_hidden_states = True
        
    def forward(self, pixel_values, labels=None, attention_mask=None):
        outputs = self.vit(
            pixel_values=pixel_values,
            output_attentions=self.config.output_attentions,
            output_hidden_states=self.config.output_hidden_states,
            return_dict=True,
        )
        return outputs

# --- 2. Data Loader & Transform Setup (Modified for HF Dataset images) ---
# Removed load_image_robust as apply_vit_transforms_for_all_tokens will directly process PIL Images from HF Dataset

def apply_vit_transforms_for_all_tokens(examples, processor_size, image_mean, image_std):
    """
    Applies standard test-time transformations to a batch of images from a Hugging Face Dataset.
    Expects 'image' column to contain PIL Image objects.
    """
    normalize = Normalize(mean=image_mean, std=image_std)
    
    transform_pipeline = Compose([
        Resize(processor_size),
        CenterCrop(processor_size),
        ToTensor(),
        normalize,
    ])

    pixel_values_list = []
    
    # Iterate directly over the 'image' column which contains PIL Image objects
    # The 'image_path' column might not exist or be necessary when loading from HF Hub.
    for image_pil in examples['image']: 
        if not isinstance(image_pil, PILImage.Image):
            # This should ideally not happen if dataset is loaded correctly from Hub
            # with Image feature. But as a safeguard:
            raise TypeError(f"Expected PIL Image, but got {type(image_pil)}. Check dataset 'image' column or loader.")
        
        pixel_values_list.append(transform_pipeline(image_pil.convert("RGB"))) # Ensure RGB conversion

    examples["pixel_values"] = pixel_values_list
    
    # No explicit attention mask generation here for fixed-size ViT inputs
    # If using dynamic padding/variable image sizes, this part would need attention mask creation.
    return examples

def collate_fn_vit_all_tokens(examples):
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    labels = torch.tensor([example["label"] for example in examples]) # Assuming 'label' column exists
    
    return {"pixel_values": pixel_values, "labels": labels}

# --- 3. Generate Embeddings (Adapted for ViT All Tokens) ---
def generate_vit_all_tokens_similarity(model, dataloader, device, num_layers, hidden_dim, patch_size):
    model.eval() # Set model to evaluation mode
    
    total_layers_with_embedding = num_layers + 1 
    
    cos_sim_matrix_sum = torch.zeros((total_layers_with_embedding, total_layers_with_embedding), device=device)
    total_valid_tokens_processed = 0 

    print("Generating layer-wise patch token cosine similarity matrix for ViT...")

    for batch_idx, batch in enumerate(tqdm(dataloader, ncols=100)):
        
        pixel_values = batch['pixel_values'].to(device, dtype=torch.float)
        
        with torch.no_grad():
            outputs = model(pixel_values=pixel_values)

        if not hasattr(outputs, 'hidden_states') or outputs.hidden_states is None:
            raise ValueError("Model outputs do not contain 'hidden_states'. "
                             "Ensure config.output_hidden_states is True when loading/initializing the model.")
        
        stacked_hidden_states = torch.stack(outputs.hidden_states, dim=0)

        hidden_states_per_token = stacked_hidden_states.permute(1, 2, 0, 3)

        flat_hidden_states = hidden_states_per_token.reshape(-1, total_layers_with_embedding, hidden_dim)

        valid_tokens = flat_hidden_states 
        
        num_valid_tokens_in_batch = valid_tokens.shape[0]
        if num_valid_tokens_in_batch == 0:
            continue
            
        norms = torch.norm(valid_tokens, dim=2, keepdim=True)
        normalized_tokens = valid_tokens / (norms + 1e-8)

        cos_sim_matrix_per_token = torch.bmm(normalized_tokens, normalized_tokens.transpose(1, 2))

        avg_cos_sim_matrix_batch = torch.mean(cos_sim_matrix_per_token, dim=0)

        cos_sim_matrix_sum += avg_cos_sim_matrix_batch
        total_valid_tokens_processed += num_valid_tokens_in_batch 
        
    if total_valid_tokens_processed == 0:
        print("No valid tokens processed. Ensure dataloader is not empty and inputs are valid.")
        return torch.zeros((total_layers_with_embedding, total_layers_with_embedding))

    overall_avg_cos_sim_matrix = cos_sim_matrix_sum / len(dataloader) 
    
    return overall_avg_cos_sim_matrix

# --- 4. Main Execution Function ---
def main():
    gc.collect()
    torch.cuda.empty_cache()
    start_time = time.time()

    # Model path needs to be either a local directory or a Hugging Face Hub model ID
    # For a trained model, it's usually a local path like "vit-base-patch16-224/checkpoint-1780"
    # If loading a base model from Hub: "google/vit-base-patch16-224"
    input_model_path = "vit-base-patch16-224/checkpoint-1830" # Example: Replace with your actual path or Hub ID
    
    # Dataset path from Hugging Face Hub
    dataset_id = "taufiktrf/AQUA20" 
    split = "train" # Default split to analyze, can be 'train', 'validation', 'test'

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load the dataset directly from Hugging Face Hub
    # This automatically downloads and loads the data
    try:
        dataset_dict = load_dataset(dataset_id)
        # Check if the loaded dataset is a DatasetDict or a single Dataset
        if isinstance(dataset_dict, DatasetDict):
            data_to_analyze = dataset_dict[split] 
        else: # If it's a single Dataset (e.g., if the repo only contains one split)
            data_to_analyze = dataset_dict
            print(f"Dataset '{dataset_id}' loaded as a single Dataset, ignoring split '{split}'.")

        print(f'Using dataset from Hugging Face Hub: {dataset_id}, split: {split}, length: {len(data_to_analyze)}')
        # Verify columns. Ensure 'image' and 'label' are present.
        print("Dataset columns:", data_to_analyze.column_names)

    except Exception as e:
        print(f"Error loading dataset from Hugging Face Hub '{dataset_id}': {e}")
        print("Please ensure the dataset ID is correct and you have internet access if it's not downloaded locally.")
        return

    # Load the processor
    processor = ViTImageProcessor.from_pretrained(input_model_path)
    print("Loaded ViTImageProcessor from:", input_model_path)

    # Load the trained ViT model
    config = AutoConfig.from_pretrained(input_model_path)
    config.output_hidden_states = True 
    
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
    processor_size = processor.size["height"]

    # Apply the ViT-specific transformations to the dataset
    print("Applying image transformations to the dataset...")
    # The .map method will now pass the PIL Image directly from the 'image' column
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
        num_transformer_layers,
        hidden_dim, 
        patch_size[0] if isinstance(patch_size, (list, tuple)) else patch_size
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