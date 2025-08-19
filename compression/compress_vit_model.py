import pickle
import numpy as np
import torch
import os
import argparse
from transformers import ViTForImageClassification, AutoConfig, ViTImageProcessor

def drop_vit_layers_by_similarity_algorithm2(original_model_path, output_model_path, similarity_matrix_path, similarity_threshold=0.98):
    """
    Loads a ViT model, identifies redundant layers based on Algorithm 2
    (farthest layer j with high similarity to i), drops them, and saves the new compressed model.

    Args:
        original_model_path (str): Path to the directory of the original trained ViT model.
        output_model_path (str): Path to save the compressed model.
        similarity_matrix_path (str): Path to the .pkl file containing the average cosine similarity matrix.
        similarity_threshold (float): Cosine similarity threshold. If Sim[i][j] >= threshold,
                                      layers from i+1 to j are considered redundant.
    """

    # 1. Load the similarity matrix Sim
    try:
        with open(similarity_matrix_path, 'rb') as f:
            similarity_matrix = pickle.load(f)
        print(f"Successfully loaded similarity matrix from: {similarity_matrix_path}")
        print(f"Shape of loaded matrix: {similarity_matrix.shape}")
    except FileNotFoundError:
        print(f"Error: Similarity matrix pickle file not found at {similarity_matrix_path}. Please generate it first.")
        return
    except Exception as e:
        print(f"An error occurred while loading the similarity matrix: {e}")
        return

    if not isinstance(similarity_matrix, np.ndarray) or similarity_matrix.ndim != 2 or similarity_matrix.shape[0] != similarity_matrix.shape[1]:
        print("Error: Loaded similarity matrix is not a valid square 2D numpy array.")
        return

    # Assuming similarity_matrix is (num_layers, num_layers) where num_layers is 13 (0-12)
    # Matrix index 0 is Input Embeddings.
    # Matrix indices 1 to 12 correspond to Transformer Layers 0 to 11.
    num_total_layers_in_matrix = similarity_matrix.shape[0] # Should be 13
    num_transformer_layers = num_total_layers_in_matrix - 1 # 12 transformer layers (0-11)

    # 2. Identify redundant layers using the similarity matrix (Algorithm 2, Lines 3-13)
    redundant_layers_marked = [False] * num_transformer_layers # True if transformer layer i is redundant
    
    # i corresponds to transformer layer index (0 to 11)
    # We start from the first transformer layer (index 0), which is matrix index 1.
    # The algorithm mentions "for i=1 to Number of layers in the model do".
    # In our case, the 'layers in the model' for redundancy refers to the transformer layers.
    # Let's map model layer 'i' to matrix index `i_matrix = i + 1`.

    i_transformer = 0 # 0-indexed transformer layer
    while i_transformer < num_transformer_layers: # Iterate for each layer i in the model
        i_matrix = i_transformer + 1 # Convert to matrix index (1-12)

        farthest_j_matrix = -1
        # for j=Number of layers in the model to i do
        # Here, 'j' refers to the transformer layer, so its matrix index is j_transformer + 1
        # Loop j from last transformer layer down to current transformer layer i
        for j_transformer in range(num_transformer_layers - 1, i_transformer, -1):
            j_matrix = j_transformer + 1 # Convert to matrix index (1-12)
            
            # If Sim[i][j] >= threshold then Break
            if similarity_matrix[i_matrix, j_matrix] >= similarity_threshold:
                farthest_j_matrix = j_matrix
                break # Found the farthest j, so break inner loop
        
        # if j > i then
        # Here, j_transformer > i_transformer and a valid farthest_j_matrix was found
        if farthest_j_matrix != -1 and farthest_j_matrix > i_matrix:
            # Mark layers from i + 1 to j as redundant layers.
            # Convert matrix indices back to 0-indexed transformer layer indices
            start_redundant_transformer_layer = i_transformer + 1
            end_redundant_transformer_layer = farthest_j_matrix - 1 # Corresponds to j_transformer
            
            for k_transformer in range(start_redundant_transformer_layer, end_redundant_transformer_layer + 1):
                if k_transformer < num_transformer_layers: # Ensure within bounds
                    redundant_layers_marked[k_transformer] = True
            
            print(f"  Layer {i_transformer} (matrix {i_matrix}) to {farthest_j_matrix-1} (matrix {farthest_j_matrix}) "
                  f"have high similarity ({similarity_matrix[i_matrix, farthest_j_matrix]:.4f}). "
                  f"Marking Transformer Layers {start_redundant_transformer_layer} to {end_redundant_transformer_layer} as redundant.")
            
            # i = j + 1
            # Update i to be the transformer layer immediately after the last redundant layer
            i_transformer = farthest_j_matrix # Next i will start from the layer following the marked block
        else:
            # If no such j is found for the given value of i, then move to the next layer.
            i_transformer += 1

    layers_to_drop = [idx for idx, is_redundant in enumerate(redundant_layers_marked) if is_redundant]
    layers_to_drop = sorted(list(set(layers_to_drop))) # Ensure unique and sorted
    
    if not layers_to_drop:
        print("No layers found to drop based on Algorithm 2 and the specified similarity threshold. Consider lowering the threshold.")
        return

    print(f"\nIdentified {len(layers_to_drop)} transformer layers to drop: {layers_to_drop}")

    # 3. Prune all layers that are marked as redundant. (Algorithm 2, Line 14)
    # Adjust layer-wise connections after pruning. (Algorithm 2, Line 15)
    
    # Load the original model's config
    config = AutoConfig.from_pretrained(original_model_path)
    original_num_transformer_layers = config.num_hidden_layers
    
    if any(l >= original_num_transformer_layers for l in layers_to_drop):
        print(f"Warning: Some identified layers to drop ({layers_to_drop}) are out of range for a model with {original_num_transformer_layers} transformer layers. Adjusting.")
        layers_to_drop = [l for l in layers_to_drop if l < original_num_transformer_layers]
        if not layers_to_drop:
            print("No valid layers to drop after range adjustment. Exiting.")
            return

    new_num_transformer_layers = original_num_transformer_layers - len(layers_to_drop)
    
    if new_num_transformer_layers <= 0:
        raise ValueError("Cannot drop all transformer layers. Must retain at least one.")

    print(f"Original model has {original_num_transformer_layers} transformer layers. "
          f"Final layers to drop: {layers_to_drop}. New model will have {new_num_transformer_layers} layers.")

    config.num_hidden_layers = new_num_transformer_layers
    
    # Load the original model to access its weights
    original_model = ViTForImageClassification.from_pretrained(original_model_path, config=AutoConfig.from_pretrained(original_model_path))

    # Create a new model with the reduced configuration
    compressed_model = ViTForImageClassification(config)

    # Copy weights from the original model to the compressed model, skipping dropped layers
    
    # Copy embedding layer
    compressed_model.vit.embeddings.load_state_dict(original_model.vit.embeddings.state_dict())

    # Copy encoder layers
    new_layer_idx = 0
    for i in range(original_num_transformer_layers):
        if i not in layers_to_drop:
            compressed_model.vit.encoder.layer[new_layer_idx].load_state_dict(
                original_model.vit.encoder.layer[i].state_dict()
            )
            new_layer_idx += 1
        else:
            print(f"Skipping transformer layer {i}")

    # Copy the classifier head
    compressed_model.classifier.load_state_dict(original_model.classifier.state_dict())

    # Save the new compressed model
    compressed_model.save_pretrained(output_model_path)
    # Also save the processor (it's unchanged and necessary for the model)
    processor = ViTImageProcessor.from_pretrained(original_model_path)
    processor.save_pretrained(output_model_path)
    
    print(f"\nCompressed model saved to: {output_model_path}")

    # 4. Fine-tune the compressed model for the target task (Algorithm 2, Line 16)
    print("\n--- Next Steps ---")
    print(f"1. **Crucially, re-fine-tune** the compressed model located at: {output_model_path}")
    print("   Load this model and run trainer.train() again on your training data.")
    print("2. Evaluate the re-fine-tuned compressed model on your test dataset.")
    print("3. Compare its performance (accuracy, F1) and size/speed with the original model.")

# --- Example Usage ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compress ViT model by dropping layers based on Algorithm 2 (CLS token similarity).")
    parser.add_argument("--original_model_path", type=str, required=True,
                        help="Path to the directory of your original trained ViT model.")
    parser.add_argument("--output_model_path", type=str, required=True,
                        help="Path to save the compressed model.")
    parser.add_argument("--similarity_matrix_path", type=str, default="vit_avg_cosine_sim_matrix.pkl",
                        help="Path to the pickle file containing the average cosine similarity matrix.")
    parser.add_argument("--similarity_threshold", type=float, default=0.80,
                        help="Cosine similarity threshold for dropping layers. If Sim[i][j] >= threshold, "
                             "layers from i+1 to j are considered redundant. Default: 0.98.")
    
    args = parser.parse_args()

    drop_vit_layers_by_similarity_algorithm2(
        args.original_model_path,
        args.output_model_path,
        args.similarity_matrix_path,
        args.similarity_threshold
    )