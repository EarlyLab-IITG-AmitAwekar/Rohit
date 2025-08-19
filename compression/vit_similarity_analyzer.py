import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from torch.utils.data import DataLoader
from transformers import ViTImageProcessor, ViTForImageClassification, AutoConfig
from datasets import Dataset # Import Dataset type for type hinting
from torchvision.transforms import (
    CenterCrop,
    Compose,
    Normalize,
    Resize,
    ToTensor,
)
from PIL import Image as PILImage # For type checking if image is already PIL
import os # For os.path.join if saving locally

# --- Helper Functions (kept outside the class for clarity, as they are general utilities) ---

def _apply_vit_transforms_for_all_tokens(examples, processor_size, image_mean, image_std):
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
    for image_pil in examples['image']: 
        if not isinstance(image_pil, PILImage.Image):
            raise TypeError(f"Expected PIL Image, but got {type(image_pil)}. Check dataset 'image' column or loader.")
        
        pixel_values_list.append(transform_pipeline(image_pil.convert("RGB")))

    examples["pixel_values"] = pixel_values_list
    return examples

def _collate_fn_vit_all_tokens(examples):
    """Collates a list of examples into a batch for the DataLoader."""
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    labels = torch.tensor([example["label"] for example in examples])
    
    return {"pixel_values": pixel_values, "labels": labels}

# --- Custom ViT Model Class (Ensures hidden states output) ---
class _ViTEmbeddingModelAllTokens(ViTForImageClassification):
    """
    A wrapper around ViTForImageClassification to ensure hidden states are outputted.
    """
    def __init__(self, config):
        super().__init__(config)
        config.output_hidden_states = True
        
    def forward(self, pixel_values, labels=None, attention_mask=None):
        outputs = self.vit(
            pixel_values=pixel_values,
            output_attentions=self.config.output_attentions,
            output_hidden_states=self.config.output_hidden_states,
            return_dict=True,
        )
        return outputs


# --- The ViTSimilarityMatrixGenerator Class ---
class ViTSimilarityMatrixGenerator:
    def __init__(self, model_path: str, device: torch.device):
        """
        Initializes the generator with the model and device.

        Args:
            model_path (str): Path to the directory of the trained ViT model.
            device (torch.device): The device to run inference on ('cuda' or 'cpu').
        """
        self.model_path = model_path
        self.device = device
        
        # Load processor and model during initialization
        print(f"Initializing ViTSimilarityMatrixGenerator for model: {model_path} on device: {device}")
        self.processor = ViTImageProcessor.from_pretrained(model_path)
        
        config = AutoConfig.from_pretrained(model_path)
        config.output_hidden_states = True
        self.model = _ViTEmbeddingModelAllTokens.from_pretrained(model_path, config=config)
        self.model.to(device)
        self.model.eval() # Set model to evaluation mode

        self.hidden_dim = self.model.config.hidden_size
        self.num_transformer_layers = self.model.config.num_hidden_layers
        self.total_layers_with_embedding = self.num_transformer_layers + 1 # Input embedding + transformer layers
        
        print(f"Model Hidden Dimension: {self.hidden_dim}")
        print(f"Number of Transformer Layers: {self.num_transformer_layers}")
        print(f"Total layers for similarity matrix: {self.total_layers_with_embedding}")

    def generate_matrix(self, dataset_to_analyze: Dataset, batch_size: int = 32) -> np.ndarray:
        """
        Generates the average cosine similarity matrix of all valid patch/CLS token embeddings
        across all layers of the ViT model on the provided dataset split.

        Args:
            dataset_to_analyze (Dataset): The Hugging Face Dataset object (e.g., dataset_dict['train']).
            batch_size (int): Batch size for processing the dataset.
            save_path (str, optional): If provided, the generated similarity matrix
                                       will be saved as a pickle file at this path.

        Returns:
            np.ndarray: The average cosine similarity matrix (num_layers x num_layers).
        """
        print(f"\nGenerating similarity matrix for dataset of length: {len(dataset_to_analyze)}")

        # Get processor settings for transformations
        image_mean, image_std = self.processor.image_mean, self.processor.image_std
        processor_size = self.processor.size["height"]

        # Apply transformations to the dataset
        # Note: set_transform modifies the dataset in place.
        dataset_to_analyze.set_transform(
            lambda examples: _apply_vit_transforms_for_all_tokens(examples, processor_size, image_mean, image_std)
        )
        print("Transformations applied to dataset.")

        # Create DataLoader
        dataloader = DataLoader(dataset_to_analyze, shuffle=False, batch_size=batch_size, collate_fn=_collate_fn_vit_all_tokens)
        print(f"Created DataLoader with batch size: {batch_size}")

        # --- Generate the average cosine similarity matrix ---
        cos_sim_matrix_sum = torch.zeros((self.total_layers_with_embedding, self.total_layers_with_embedding), device=self.device)
        
        print("Processing batches to compute similarity...")

        for batch_idx, batch in enumerate(tqdm(dataloader, ncols=100)):
            pixel_values = batch['pixel_values'].to(self.device, dtype=torch.float)
            
            with torch.no_grad():
                outputs = self.model(pixel_values=pixel_values)

            stacked_hidden_states = torch.stack(outputs.hidden_states, dim=0)
            hidden_states_per_token = stacked_hidden_states.permute(1, 2, 0, 3)
            flat_hidden_states = hidden_states_per_token.reshape(-1, self.total_layers_with_embedding, self.hidden_dim)

            valid_tokens = flat_hidden_states 
            
            num_valid_tokens_in_batch = valid_tokens.shape[0]
            if num_valid_tokens_in_batch == 0:
                continue
                
            norms = torch.norm(valid_tokens, dim=2, keepdim=True)
            normalized_tokens = valid_tokens / (norms + 1e-8)

            cos_sim_matrix_per_token = torch.bmm(normalized_tokens, normalized_tokens.transpose(1, 2))

            avg_cos_sim_matrix_batch = torch.mean(cos_sim_matrix_per_token, dim=0)

            cos_sim_matrix_sum += avg_cos_sim_matrix_batch
            
        if len(dataloader) == 0:
            print("No batches processed. Dataloader was empty.")
            return np.zeros((self.total_layers_with_embedding, self.total_layers_with_embedding))

        overall_avg_cos_sim_matrix_tensor = cos_sim_matrix_sum / len(dataloader) 
        avg_cos_sim_matrix_np = np.round(overall_avg_cos_sim_matrix_tensor.cpu().numpy(), 4)

    
        
        return avg_cos_sim_matrix_np