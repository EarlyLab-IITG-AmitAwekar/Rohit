import torch
from datasets import load_dataset
from transformers import ViTForImageClassification, ViTImageProcessor, AutoConfig
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torch.utils.data import DataLoader
from torchvision.transforms import (
            CenterCrop,
            Compose,
            Normalize,
            RandomHorizontalFlip,
            RandomResizedCrop,
            ToTensor,
            Resize,
        )
from PIL import Image as PILImage
import os
import time # Import the time module for latency measurement

def evaluate_model_with_latency(model_path, batch_size=32, output_dir="./evaluation_with_latency_results"):
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Load the dataset
    dataset = load_dataset("taufiktrf/AQUA20")

    test_ds = dataset["test"]

    # Get label mappings
    id2label = {id: label for id, label in enumerate(test_ds.features["label"].names)}
    label2id = {label: id for id, label in id2label.items()}
    id2label, id2label[test_ds[0]["label"]]
    class_names = [id2label[i] for i in sorted(id2label.keys())]

    # Load the processor
    processor = ViTImageProcessor.from_pretrained(model_path)

    # Get configurations from ViT processor
    image_mean, image_std = processor.image_mean, processor.image_std
    size = processor.size["height"]

    # Normalizes the image pixels by subtracting the mean and dividing by the std from the pretrained model configurations
    normalize = Normalize(mean=image_mean, std=image_std)

    test_transforms = Compose([
        Resize(size),
        CenterCrop(size),
        ToTensor(),
        normalize,
    ])

    def apply_test_transforms(examples):
        examples["pixel_values"] = [test_transforms(image.convert("RGB")) for image in examples["image"]]
        return examples

    test_ds.set_transform(apply_test_transforms)

    def collate_fn(examples):
        # Stacks the pixel values of all examples into a single tensor and collects labels into a tensor
        pixel_values = torch.stack([example["pixel_values"] for example in examples])
        labels = torch.tensor([example["label"] for example in examples])
        return {"pixel_values": pixel_values, "labels": labels}

    # Load the model
    config = AutoConfig.from_pretrained(model_path)
    config.output_hidden_states = False 
    model = ViTForImageClassification.from_pretrained(
        model_path,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True
    )

    model.to(device)
    model.eval() # Set model to evaluation mode
    print(f"Loaded model from: {model_path}")

    # Create DataLoader
    test_dataloader = torch.utils.data.DataLoader(
        test_ds,
        batch_size=batch_size,
        collate_fn=collate_fn
    )
    print(f"Created DataLoader with batch size: {batch_size}")

    # --- Perform Inference and Measure Latency ---
    all_predictions = []
    all_true_labels = []
    inference_times = [] # To store time taken for each batch

    print("\nStarting inference and latency measurement on the test dataset...")
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_dataloader):
            pixel_values = batch['pixel_values'].to(device)
            labels = batch['labels'].to(device)

            # --- Latency Measurement ---
            if device == 'cuda':
                torch.cuda.synchronize() # Wait for GPU to finish previous tasks
            start_time = time.perf_counter()

            outputs = model(pixel_values=pixel_values)
            logits = outputs.logits

            if device == 'cuda':
                torch.cuda.synchronize() # Wait for GPU to finish current task
            end_time = time.perf_counter()
            # ---------------------------

            inference_times.append(end_time - start_time)

            predictions = torch.argmax(logits, dim=-1).cpu().numpy()
            true_labels = labels.cpu().numpy()

            all_predictions.extend(predictions.tolist())
            all_true_labels.extend(true_labels.tolist())
            
    print("Inference complete.")

    # --- Calculate Latency Metrics ---
    total_inference_time = sum(inference_times)
    num_samples = len(all_true_labels)
    # Average latency per batch
    avg_latency_per_batch = total_inference_time / len(test_dataloader) if len(test_dataloader) > 0 else 0
    # Average latency per sample (total time / total samples)
    avg_latency_per_sample = total_inference_time / num_samples if num_samples > 0 else 0

    # --- Create output directory ---
    os.makedirs(output_dir, exist_ok=True)

    # --- Save Metrics to a text file ---
    results_txt_path = os.path.join(output_dir, "evaluation_results.txt")
    with open(results_txt_path, "w") as f_txt:
        f_txt.write("--- Evaluation Metrics ---\n")
        
        accuracy = accuracy_score(all_true_labels, all_predictions)
        f1 = f1_score(all_true_labels, all_predictions, average='weighted')
        precision = precision_score(all_true_labels, all_predictions, average='weighted', zero_division=0)
        recall = recall_score(all_true_labels, all_predictions, average='weighted', zero_division=0)

        f_txt.write(f"Accuracy: {accuracy:.4f}\n")
        f_txt.write(f"F1 Score (weighted): {f1:.4f}\n")
        f_txt.write(f"Precision (weighted): {precision:.4f}\n")
        f_txt.write(f"Recall (weighted): {recall:.4f}\n")

        f_txt.write("\n--- Latency Metrics ---\n")
        f_txt.write(f"Total Inference Time: {total_inference_time:.4f} seconds\n")
        f_txt.write(f"Average Latency per Batch ({batch_size} samples/batch): {avg_latency_per_batch:.4f} seconds\n")
        f_txt.write(f"Average Latency per Sample: {avg_latency_per_sample:.6f} seconds\n") # Higher precision for per-sample

        f_txt.write("\n--- Classification Report ---\n")
        report = classification_report(all_true_labels, all_predictions, target_names=class_names, zero_division=0)
        f_txt.write(report)
        f_txt.write("----------------------------\n")

        print(f"Evaluation results (accuracy & latency) saved to: {results_txt_path}")

        # --- Generate and Save Confusion Matrix (image and text) ---
        print("\nGenerating confusion matrix...")

        cm = confusion_matrix(all_true_labels, all_predictions, labels=list(label2id.values()))

        # Save confusion matrix as image
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names)
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.title('Confusion Matrix')
        plt.tight_layout()

        confusion_matrix_image_path = os.path.join(output_dir, "confusion_matrix.png")
        plt.savefig(confusion_matrix_image_path, dpi=300)
        print(f"Confusion matrix image saved to: {confusion_matrix_image_path}")
        plt.close()

# --- Main Execution ---
if __name__ == "__main__":

    model_path = "compressed-models/vit-base-patch16-224/checkpoint-810/"
    batch_size = 16
    output_dir = model_path

    evaluate_model_with_latency(
        model_path,
        batch_size,
        output_dir
    )