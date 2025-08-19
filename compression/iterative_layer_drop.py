import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset
from transformers import (
    ViTImageProcessor,
    ViTForImageClassification,
    AutoConfig,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)
from datasets import load_dataset, DatasetDict
from torchvision.transforms import (
    CenterCrop,
    Compose,
    Normalize,
    RandomHorizontalFlip,
    RandomResizedCrop,
    Resize,
    ToTensor,
)
from PIL import Image as PILImage
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report
import os
import time
import shutil

# --- 1. Helper Functions & Classes ---

def _apply_vit_transforms(examples, processor_size, image_mean, image_std, is_training=False):
    """Applies transformations to a batch of images."""
    normalize = Normalize(mean=image_mean, std=image_std)
    
    if is_training:
        transform_pipeline = Compose([
            RandomResizedCrop(processor_size),
            RandomHorizontalFlip(),
            ToTensor(),
            normalize,
        ])
    else:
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

def _collate_fn(examples):
    """Collates a list of examples into a batch for the DataLoader."""
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    labels = torch.tensor([example["label"] for example in examples])
    return {"pixel_values": pixel_values, "labels": labels}

class _ViTEmbeddingModelAllTokens(ViTForImageClassification):
    """A wrapper around ViTForImageClassification to ensure hidden states are outputted."""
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

class ViTSimilarityMatrixGenerator:
    def __init__(self, model_path: str, device: torch.device):
        self.model_path = model_path
        self.device = device
        
        self.processor = ViTImageProcessor.from_pretrained(model_path)
        
        config = AutoConfig.from_pretrained(model_path)
        config.output_hidden_states = True
        self.model = _ViTEmbeddingModelAllTokens.from_pretrained(model_path, config=config)
        self.model.to(device)
        self.model.eval()

        self.hidden_dim = self.model.config.hidden_size
        self.num_transformer_layers = self.model.config.num_hidden_layers
        self.total_layers_with_embedding = self.num_transformer_layers + 1 

    def generate_matrix(self, dataset_to_analyze: Dataset, batch_size: int = 16) -> np.ndarray:
        image_mean, image_std = self.processor.image_mean, self.processor.image_std
        processor_size = self.processor.size["height"]

        dataset_to_analyze.set_transform(
            lambda examples: _apply_vit_transforms(examples, processor_size, image_mean, image_std, is_training=False)
        )

        dataloader = DataLoader(dataset_to_analyze, shuffle=False, batch_size=batch_size, collate_fn=_collate_fn)

        cos_sim_matrix_sum = torch.zeros((self.total_layers_with_embedding, self.total_layers_with_embedding), device=self.device)
        
        for batch_idx, batch in enumerate(tqdm(dataloader, ncols=100, desc="Generating Sim Matrix")):
            pixel_values = batch['pixel_values'].to(self.device, dtype=torch.float)
            
            with torch.no_grad():
                outputs = self.model(pixel_values=pixel_values)

            if not hasattr(outputs, 'hidden_states') or outputs.hidden_states is None:
                raise ValueError("Model outputs do not contain 'hidden_states'. Ensure config.output_hidden_states is True.")
            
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
            return np.zeros((self.total_layers_with_embedding, self.total_layers_with_embedding))

        overall_avg_cos_sim_matrix_tensor = cos_sim_matrix_sum / len(dataloader) 
        avg_cos_sim_matrix_np = np.round(overall_avg_cos_sim_matrix_tensor.cpu().numpy(), 4)
        
        return avg_cos_sim_matrix_np

# --- 2. Core Functions for Iterative Dropping Flow ---

def _drop_single_vit_layer(source_model_path: str, layer_to_drop_idx: int, dest_model_path: str):
    """Loads a ViT model, removes a single specified transformer layer, and saves the new model."""
    current_config = AutoConfig.from_pretrained(source_model_path)
    original_num_transformer_layers = current_config.num_hidden_layers
    
    if not (0 <= layer_to_drop_idx < original_num_transformer_layers):
        raise ValueError(f"Layer to drop index {layer_to_drop_idx} out of bounds for {original_num_transformer_layers} layers.")

    current_config.num_hidden_layers -= 1
    if current_config.num_hidden_layers <= 0:
        raise ValueError("Cannot drop all transformer layers. Must retain at least one.")

    current_model = ViTForImageClassification.from_pretrained(source_model_path, config=AutoConfig.from_pretrained(source_model_path))
    new_model = ViTForImageClassification(current_config)

    new_model.vit.embeddings.load_state_dict(current_model.vit.embeddings.state_dict())

    new_layer_idx = 0
    for i in range(original_num_transformer_layers):
        if i == layer_to_drop_idx:
            continue
        new_model.vit.encoder.layer[new_layer_idx].load_state_dict(
            current_model.vit.encoder.layer[i].state_dict()
        )
        new_layer_idx += 1

    new_model.classifier.load_state_dict(current_model.classifier.state_dict())

    new_model.save_pretrained(dest_model_path)
    ViTImageProcessor.from_pretrained(source_model_path).save_pretrained(dest_model_path)
    
def _run_fine_tuning(model_path: str, train_ds: Dataset, val_ds: Dataset, processor: ViTImageProcessor,
                     id2label: dict, label2id: dict, num_epochs: int, train_batch_size: int, output_dir: str):
    """Runs a short fine-tuning session for the given model."""
    
    model = ViTForImageClassification.from_pretrained(
        model_path,
        num_labels=len(id2label),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True
    )

    image_mean, image_std = processor.image_mean, processor.image_std
    processor_size = processor.size["height"]
    train_ds.set_transform(
        lambda examples: _apply_vit_transforms(examples, processor_size, image_mean, image_std, is_training=True)
    )
    val_ds.set_transform(
        lambda examples: _apply_vit_transforms(examples, processor_size, image_mean, image_std, is_training=False)
    )
    
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        accuracy = accuracy_score(labels, predictions)
        f1 = f1_score(labels, predictions, average='weighted')
        return {"accuracy": accuracy, "f1_score": f1}

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=train_batch_size,
        eval_strategy="epoch",
        num_train_epochs=num_epochs,
        fp16=True,
        save_strategy="no",
        logging_steps=10,
        learning_rate=1e-5,
        remove_unused_columns=False,
        load_best_model_at_end=False,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=_collate_fn,
        tokenizer=processor,
        compute_metrics=compute_metrics,
    )
    trainer.train()

def _evaluate_model(model_path: str, eval_ds: Dataset, processor: ViTImageProcessor,
                    id2label: dict, label2id: dict, batch_size: int) -> dict:
    """Evaluates a model and returns a dictionary of metrics."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = ViTForImageClassification.from_pretrained(
        model_path,
        num_labels=len(id2label),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True
    )
    model.to(device)
    model.eval()

    image_mean, image_std = processor.image_mean, processor.image_std
    processor_size = processor.size["height"]
    eval_ds.set_transform(
        lambda examples: _apply_vit_transforms(examples, processor_size, image_mean, image_std, is_training=False)
    )

    dataloader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False, collate_fn=_collate_fn)

    all_predictions = []
    all_true_labels = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            pixel_values = batch['pixel_values'].to(device)
            labels = batch['labels'].to(device)
            outputs = model(pixel_values=pixel_values)
            logits = outputs.logits
            predictions = torch.argmax(logits, dim=-1).cpu().numpy()
            all_predictions.extend(predictions.tolist())
            all_true_labels.extend(labels.cpu().numpy().tolist())

    accuracy = accuracy_score(all_true_labels, all_predictions)
    f1 = f1_score(all_true_labels, all_predictions, average='weighted')
    precision = precision_score(all_true_labels, all_predictions, average='weighted', zero_division=0)
    recall = recall_score(all_true_labels, all_predictions, average='weighted', zero_division=0)
    
    class_names = [id2label[i] for i in sorted(id2label.keys())]
    report = classification_report(all_true_labels, all_predictions, target_names=class_names, zero_division=0)

    return {
        "accuracy": accuracy,
        "f1_score": f1,
        "precision": precision,
        "recall": recall,
        "classification_report": report,
    }

# --- 3. Main Iterative Layer Dropping Orchestration ---

def iterative_vit_pruning(
    initial_model_path: str,
    dataset_id: str,
    output_base_dir: str,
    similarity_threshold: float = 0.98,
    max_layers_to_drop: int = 3,
    refine_epochs_per_iter: int = 3,
    train_batch_size: int = 16,
    eval_batch_size: int = 32,
    sim_matrix_batch_size: int = 16
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    os.makedirs(output_base_dir, exist_ok=True)
    log_file_path = os.path.join(output_base_dir, "pruning_log.txt")

    def log_message(message, to_console=True):
        with open(log_file_path, "a") as f:
            f.write(message + "\n")
        if to_console:
            print(message)

    log_message(f"Starting iterative ViT pruning. Log file: {log_file_path}")
    log_message(f"Using device: {device}")

    # Load Dataset
    try:
        dataset_dict = load_dataset(dataset_id)
        train_ds = dataset_dict['train']
        val_ds = dataset_dict['validation'] if 'validation' in dataset_dict else dataset_dict['test']
        test_ds = dataset_dict['test']
        
        if 'label' in train_ds.features and hasattr(train_ds.features['label'], 'names'):
            id2label = {i: name for i, name in enumerate(train_ds.features['label'].names)}
        else:
            id2label = {0: 'class_0', 1: 'class_1'} # ADJUST THIS IF YOUR CLASSES ARE DIFFERENT
        label2id = {v: k for k, v in id2label.items()}

        log_message(f"Loaded datasets: Train ({len(train_ds)}), Val ({len(val_ds)}), Test ({len(test_ds)})")
        log_message(f"Label mappings: {id2label}")

    except Exception as e:
        log_message(f"Error loading dataset from Hugging Face Hub '{dataset_id}': {e}", to_console=True)
        log_message("Please ensure the dataset ID is correct and has 'train', 'validation'/'test' splits, and 'label' column.", to_console=True)
        return

    # Initialize current model path
    current_model_path = os.path.join(output_base_dir, "model_iter_0_original")
    if os.path.exists(current_model_path):
        shutil.rmtree(current_model_path)
    shutil.copytree(initial_model_path, current_model_path)
    log_message(f"Starting iterative pruning with initial model at: {current_model_path}")

    # Get baseline accuracy
    log_message("\n--- Calculating Baseline Accuracy ---")
    processor_for_eval = ViTImageProcessor.from_pretrained(current_model_path)
    baseline_metrics = _evaluate_model(
        current_model_path, test_ds, processor_for_eval, id2label, label2id, eval_batch_size
    )
    
    # Initialize current_metrics with baseline values so it's always defined
    current_metrics = baseline_metrics
    current_accuracy = baseline_metrics['accuracy'] # Initialize current_accuracy as well

    log_message(f"Initial Model Baseline Accuracy: {baseline_metrics['accuracy']:.4f}")
    log_message(f"Initial Model F1 Score: {baseline_metrics['f1_score']:.4f}")
    log_message(f"Initial Model Classification Report:\n{baseline_metrics['classification_report']}")
    
    all_dropped_layers = set()
    iteration = 0
    
    while len(all_dropped_layers) < max_layers_to_drop:
        iteration += 1
        log_message(f"\n{'='*80}\n--- Iteration {iteration}: Layers dropped so far: {sorted(list(all_dropped_layers))} ---")
        
        # 1. Generate Similarity Matrix for the CURRENT model
        log_message(f"Generating similarity matrix for model at: {current_model_path}")
        sim_matrix_generator = ViTSimilarityMatrixGenerator(model_path=current_model_path, device=device)
        sim_matrix = sim_matrix_generator.generate_matrix(train_ds, batch_size=sim_matrix_batch_size)
        
        # 2. Identify Redundant Layer (Algorithm 2 Adaptation)
        layer_to_drop_candidate = None
        highest_sim_for_candidate = -1.0
        
        num_transformer_layers_in_current_model = sim_matrix.shape[0] - 1
        
        for i_transformer_idx in range(num_transformer_layers_in_current_model):
            for j_transformer_idx in range(i_transformer_idx + 1, num_transformer_layers_in_current_model):
                
                i_matrix_idx = i_transformer_idx + 1
                j_matrix_idx = j_transformer_idx + 1
                
                sim_score = sim_matrix[i_matrix_idx, j_matrix_idx]

                if sim_score >= similarity_threshold and sim_score > highest_sim_for_candidate:
                    layer_to_drop_candidate = j_transformer_idx
                    highest_sim_for_candidate = sim_score
        
        if layer_to_drop_candidate is None:
            log_message("No suitable layer found to drop based on similarity threshold. Stopping iterative pruning.")
            break
        
        log_message(f"Identified Transformer Layer {layer_to_drop_candidate} to drop (similarity: {highest_sim_for_candidate:.4f}).")
        
        # 3. Drop the layer
        next_model_path = os.path.join(output_base_dir, f"model_iter_{iteration}_dropped_L{layer_to_drop_candidate}")
        
        _drop_single_vit_layer(current_model_path, layer_to_drop_candidate, next_model_path)
        all_dropped_layers.add(layer_to_drop_candidate)

        # 4. Re-fine-tune the new compressed model
        refine_output_dir = os.path.join(output_base_dir, f"refine_logs_iter_{iteration}")
        log_message(f"Re-fine-tuning model at: {next_model_path} for {refine_epochs_per_iter} epochs.")
        _run_fine_tuning(next_model_path, train_ds, val_ds, processor_for_eval, id2label, label2id, refine_epochs_per_iter, train_batch_size, refine_output_dir)
        
        # 5. Evaluate the re-fine-tuned model
        log_message(f"Evaluating re-fine-tuned model at: {next_model_path}")
        current_metrics = _evaluate_model(next_model_path, test_ds, processor_for_eval, id2label, label2id, eval_batch_size)
        current_accuracy = current_metrics['accuracy']

        log_message(f"Iteration {iteration} Metrics:")
        log_message(f"  Accuracy: {current_metrics['accuracy']:.4f}")
        log_message(f"  F1 Score: {current_metrics['f1_score']:.4f}")
        log_message(f"  Precision: {current_metrics['precision']:.4f}")
        log_message(f"  Recall: {current_metrics['recall']:.4f}")
        log_message(f"  Classification Report:\n{current_metrics['classification_report']}")
        
        # Update current model path for next iteration
        current_model_path = next_model_path
        
    log_message(f"\n{'='*80}\n--- Iterative Layer Dropping Complete ---")
    log_message(f"Final Model Path: {current_model_path}")
    log_message(f"Total Layers Dropped (original indices): {sorted(list(all_dropped_layers))}")
    log_message(f"Final Model Evaluation (from last iteration):\n  Accuracy: {current_metrics['accuracy']:.4f}\n  F1 Score: {current_metrics['f1_score']:.4f}")


# --- Main Execution (Hardcoded Parameters) ---
if __name__ == "__main__":
    # --- Hardcoded Parameters ---
    INITIAL_MODEL_PATH = "./vit-base-patch16-224/checkpoint-1830" # Path to your initial trained ViT model
    DATASET_ID = "taufiktrf/AQUA20" # Hugging Face Hub dataset ID
    OUTPUT_BASE_DIR = "./pruning_run_1" # Base directory for all results
    SIMILARITY_THRESHOLD = 0.90 # Cosine similarity threshold for identifying redundant layers
    MAX_LAYERS_TO_DROP = 6 # Maximum number of transformer layers to attempt dropping
    REFINE_EPOCHS_PER_ITER = 2 # Number of epochs to re-fine-tune after each layer drop
    TRAIN_BATCH_SIZE = 32 # Batch size for re-fine-tuning
    EVAL_BATCH_SIZE = 32 # Batch size for evaluation
    SIM_MATRIX_BATCH_SIZE = 32 # Batch size for similarity matrix generation
    # ---------------------------

    iterative_vit_pruning(
        initial_model_path=INITIAL_MODEL_PATH,
        dataset_id=DATASET_ID,
        output_base_dir=OUTPUT_BASE_DIR,
        similarity_threshold=SIMILARITY_THRESHOLD,
        max_layers_to_drop=MAX_LAYERS_TO_DROP,
        refine_epochs_per_iter=REFINE_EPOCHS_PER_ITER,
        train_batch_size=TRAIN_BATCH_SIZE,
        eval_batch_size=EVAL_BATCH_SIZE,
        sim_matrix_batch_size=SIM_MATRIX_BATCH_SIZE
    )