import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

def visualize_similarity_matrix(pickle_file_path, output_image_path, title="Average Cosine Similarity Matrix (ViT Layers)"):

    # 1. Load the similarity matrix from the pickle file
    try:
        with open(pickle_file_path, 'rb') as f:
            similarity_matrix = pickle.load(f)
        print(f"Successfully loaded similarity matrix from: {pickle_file_path}")
        print(f"Shape of loaded matrix: {similarity_matrix.shape}")
    except FileNotFoundError:
        print(f"Error: Pickle file not found at {pickle_file_path}")
        return
    except Exception as e:
        print(f"An error occurred while loading the pickle file: {e}")
        return

    # Ensure it's a NumPy array (it should be, based on your generation script)
    if not isinstance(similarity_matrix, np.ndarray):
        print("Warning: Loaded object is not a NumPy array. Attempting conversion.")
        similarity_matrix = np.array(similarity_matrix)

    # 2. Generate the heatmap
    plt.figure(figsize=(15, 12)) # Adjust figure size as needed

    # Generate labels for the layers (Input Embeddings, Layer 1, ..., Layer 24)
    # Assuming 13 layers (1-24)
    layer_labels = ["Input Emb."] + [f"Layer {i}" for i in range(1, 13)]

    sns.heatmap(
        similarity_matrix,
        annot=True,      # Annotate cells with the similarity values
        fmt=".2f",       # Format annotations to 2 decimal places
        cmap="viridis",  # Choose a color map (e.g., 'viridis', 'plasma', 'coolwarm', 'Blues')
        linewidths=.5,   # Add lines between cells
        linecolor='black', # Color of the lines
        xticklabels=layer_labels, # Set x-axis labels
        yticklabels=layer_labels  # Set y-axis labels
    )

    plt.title(title)
    plt.xlabel("Layer Index")
    plt.ylabel("Layer Index")
    plt.tight_layout() # Adjust layout to prevent labels from overlapping

    # 3. Save the heatmap as an image
    output_dir = os.path.dirname(output_image_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir) # Create the directory if it doesn't exist

    try:
        plt.savefig(output_image_path, dpi=300) # Save with a high DPI for better quality
        print(f"Heatmap saved successfully to: {output_image_path}")
    except Exception as e:
        print(f"An error occurred while saving the heatmap: {e}")

    plt.show() # Display the plot (optional, remove if you only want to save)

if __name__ == "__main__":
    # Define paths
    pickle_file = "vit_all_tokens_avg_cosine_sim_matrix_train.pkl" # Make sure this matches where you saved it
    output_image = "vit_all_tokens_avg_cosine_sim_matrix_train.png"  # Output image file name

    visualize_similarity_matrix(pickle_file, output_image)