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
    EarlyStoppingCallback # Not directly used in current Trainer calls, but good to have if needed
)
from datasets import load_dataset, DatasetDict, ClassLabel # Import ClassLabel for type checking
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
    
def _run_distillation_pretraining(
    student_model_path: str,
    teacher_model_path: str,
    train_ds: Dataset,
    val_ds: Dataset,
    processor: ViTImageProcessor,
    id2label: dict, label2id: dict,
    distill_epochs: int,
    train_batch_size: int,
    output_dir: str,
    teacher_layer_idx: int,
    student_layer_idx: int,
    learning_rate: float = 1e-5,
    freeze_student_layers_except_last: bool = False
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    teacher_config = AutoConfig.from_pretrained(teacher_model_path)
    teacher_config.output_hidden_states = True
    teacher_model = ViTForImageClassification.from_pretrained(teacher_model_path, config=teacher_config)
    teacher_model.to(device)
    teacher_model.eval()
    
    student_config = AutoConfig.from_pretrained(student_model_path)
    student_config.output_hidden_states = True
    student_model = ViTForImageClassification.from_pretrained(student_model_path, config=student_config)
    student_model.to(device)
    student_model.train()

    if freeze_student_layers_except_last:
        for param in student_model.parameters():
            param.requires_grad = False
        
        for param in student_model.classifier.parameters():
            param.requires_grad = True
        
        last_transformer_layer_index = student_model.config.num_hidden_layers - 1
        if last_transformer_layer_index >= 0:
            for param in student_model.vit.encoder.layer[last_transformer_layer_index].parameters():
                param.requires_grad = True
        
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, student_model.parameters()),
        lr=learning_rate
    )
    loss_fn = nn.MSELoss()

    processor_for_transforms = ViTImageProcessor.from_pretrained(student_model_path)
    image_mean, image_std = processor_for_transforms.image_mean, processor_for_transforms.image_std
    processor_size = processor_for_transforms.size["height"]

    train_ds.set_transform(
        lambda examples: _apply_vit_transforms(examples, processor_size, image_mean, image_std, is_training=True)
    )
    val_ds.set_transform(
        lambda examples: _apply_vit_transforms(examples, processor_size, image_mean, image_std, is_training=False)
    )

    train_dataloader = DataLoader(train_ds, batch_size=train_batch_size, shuffle=True, collate_fn=_collate_fn)
    val_dataloader = DataLoader(val_ds, batch_size=train_batch_size, shuffle=False, collate_fn=_collate_fn)

    best_val_distill_loss = float('inf')
    
    for epoch in range(distill_epochs):
        student_model.train()
        total_train_loss = 0.0
        optimizer.zero_grad()

        for batch_idx, batch in enumerate(tqdm(train_dataloader, desc=f"Distill Epoch {epoch+1} Train")):
            pixel_values = batch['pixel_values'].to(device)

            with torch.no_grad():
                teacher_outputs = teacher_model(pixel_values=pixel_values)
                teacher_target_embedding = teacher_outputs.hidden_states[teacher_layer_idx]

            student_outputs = student_model(pixel_values=pixel_values)
            student_output_embedding = student_outputs.hidden_states[student_layer_idx]
            
            loss = loss_fn(student_output_embedding, teacher_target_embedding)
            loss.backward()
            total_train_loss += loss.item()

            optimizer.step()
            optimizer.zero_grad()
        
        avg_train_loss = total_train_loss / len(train_dataloader)

        student_model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(val_dataloader, desc=f"Distill Epoch {epoch+1} Val")):
                pixel_values = batch['pixel_values'].to(device)

                teacher_outputs = teacher_model(pixel_values=pixel_values)
                teacher_target_embedding = teacher_outputs.hidden_states[teacher_layer_idx]

                student_outputs = student_model(pixel_values=pixel_values)
                student_output_embedding = student_outputs.hidden_states[student_layer_idx]
                
                val_loss = loss_fn(student_output_embedding, teacher_target_embedding)
                total_val_loss += val_loss.item()
        
        avg_val_loss = total_val_loss / len(val_dataloader)

        if avg_val_loss < best_val_distill_loss:
            best_val_distill_loss = avg_val_loss
            student_model.save_pretrained(output_dir)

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
        
        if isinstance(logits, tuple):
            logits = logits[0]
        
        predictions = np.argmax(logits, axis=-1)
        
        accuracy = accuracy_score(labels, predictions)
        f1 = f1_score(labels, predictions, average='weighted')
        return {"accuracy": accuracy, "f1_score": f1}

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=train_batch_size,
        eval_strategy="no", # Evaluate at each epoch end
        num_train_epochs=num_epochs,
        fp16=True,
        save_strategy="no", # Save at the end of each epoch
        save_total_limit=1,    # Keep only the last (or best if metric_for_best_model is set)
        load_best_model_at_end=True, # Load the best model from this short fine-tuning run
        metric_for_best_model="accuracy", # Monitor accuracy for best model
        greater_is_better=True, # For accuracy, higher is better
        logging_steps=10,
        learning_rate=1e-5,
        remove_unused_columns=False,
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

    # Explicitly save the best model from this fine-tuning run to the output_dir
    trainer.save_model(output_dir)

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

    image_mean, image_std = processor.image_mean, processor.image_mean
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
            true_labels = labels.cpu().numpy()
            all_predictions.extend(predictions.tolist())
            all_true_labels.extend(true_labels.tolist())

    # --- IMPROVED ID2LABEL INFERENCE FOR REPORTING ---
    # Determine all unique labels observed in true labels and predictions
    unique_true_labels_observed = np.unique(all_true_labels).tolist()
    unique_predictions_observed = np.unique(all_predictions).tolist()
    
    all_observed_labels = sorted(list(set(unique_true_labels_observed + unique_predictions_observed)))

    # Create target_names for classification_report based on observed labels
    # Use id2label for known names, fallback to 'class_X' for unexpected
    report_target_names = []
    for label_id in all_observed_labels:
        if label_id in id2label:
            report_target_names.append(id2label[label_id])
        else:
            report_target_names.append(f'class_{label_id}_UNKNOWN')
            print(f"WARNING: Label ID {label_id} found in data/predictions but not in id2label. Using fallback name.")
    # --- End IMPROVED ID2LABEL INFERENCE ---

    accuracy = accuracy_score(all_true_labels, all_predictions)
    f1 = f1_score(all_true_labels, all_predictions, average='weighted')
    precision = precision_score(all_true_labels, all_predictions, average='weighted', zero_division=0)
    recall = recall_score(all_true_labels, all_predictions, average='weighted', zero_division=0)
    
    # Pass the dynamically created report_target_names
    report = classification_report(all_true_labels, all_predictions, target_names=report_target_names, zero_division=0)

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
    target_layers: int = 6,
    distill_epochs_per_iter: int = 3,
    refine_epochs_per_iter: int = 2,
    train_batch_size: int = 16,
    eval_batch_size: int = 32,
    sim_matrix_batch_size: int = 16, # Reintroduced for similarity matrix generation
    distill_learning_rate: float = 1e-5,
    freeze_student_layers_except_last_distill: bool = False
    # Removed specific_layers_to_drop as it's replaced by similarity-based selection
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
        
        id2label = {}
        if 'label' in train_ds.features and isinstance(train_ds.features['label'], ClassLabel):
            id2label = {i: name for i, name in enumerate(train_ds.features['label'].names)}
        else:
            all_labels_in_dataset = np.unique(train_ds['label']).tolist() + \
                                    np.unique(val_ds['label']).tolist() + \
                                    np.unique(test_ds['label']).tolist()
            unique_sorted_labels = sorted(list(set(all_labels_in_dataset)))
            id2label = {i: f'class_{unique_sorted_labels[i]}' for i in range(len(unique_sorted_labels))}
            log_message(f"WARNING: Inferred id2label from unique labels in dataset: {id2label}. Please verify this is correct.")
        
        label2id = {v: k for k, v in id2label.items()}

        log_message(f"Loaded datasets: Train ({len(train_ds)}), Val ({len(val_ds)}), Test ({len(test_ds)})")
        log_message(f"Label mappings: {id2label}")

    except Exception as e:
        log_message(f"Error loading dataset from Hugging Face Hub '{dataset_id}': {e}", to_console=True)
        log_message("Please ensure the dataset ID is correct and has 'train', 'validation'/'test' splits, and 'label' column.", to_console=True)
        return

    # Initialize current model path
    teacher_model_for_distillation_path = os.path.join(output_base_dir, "model_iter_0_original")
    if os.path.exists(teacher_model_for_distillation_path):
        shutil.rmtree(teacher_model_for_distillation_path)
    shutil.copytree(initial_model_path, teacher_model_for_distillation_path)
    log_message(f"Initial (Teacher) model for distillation: {teacher_model_for_distillation_path}")

    # Get baseline accuracy
    log_message("\n--- Calculating Baseline Accuracy (Initial Model) ---")
    processor_for_eval = ViTImageProcessor.from_pretrained(teacher_model_for_distillation_path)
    baseline_metrics = _evaluate_model(
        teacher_model_for_distillation_path, test_ds, processor_for_eval, id2label, label2id, eval_batch_size
    )
    
    current_metrics = baseline_metrics # Initialize current_metrics for final log
    
    log_message(f"Initial Model Baseline Accuracy: {baseline_metrics['accuracy']:.4f}")
    log_message(f"Initial Model F1 Score: {baseline_metrics['f1_score']:.4f}")
    log_message(f"Initial Model Classification Report:\n{baseline_metrics['classification_report']}")
    
    all_dropped_layers_original_indices = set()
    iteration = 0
    
    initial_config = AutoConfig.from_pretrained(teacher_model_for_distillation_path)
    current_num_transformer_layers = initial_config.num_hidden_layers
    
    log_message(f"Starting with {current_num_transformer_layers} transformer layers. Target: {target_layers} layers.")

    # Loop until target number of layers is reached
    while current_num_transformer_layers > target_layers:
        iteration += 1
        log_message(f"\n{'='*80}\n--- Iteration {iteration}: Current layers: {current_num_transformer_layers}. Target: {target_layers} ---")
        log_message(f"Layers dropped so far (original indices): {sorted(list(all_dropped_layers_original_indices))}")
        
        # 1. Generate Similarity Matrix for the CURRENT (previous iteration's) model
        log_message(f"Generating similarity matrix for model at: {teacher_model_for_distillation_path}")
        sim_matrix_generator = ViTSimilarityMatrixGenerator(model_path=teacher_model_for_distillation_path, device=device)
        sim_matrix = sim_matrix_generator.generate_matrix(train_ds, batch_size=sim_matrix_batch_size)
        
        # 2. Identify Redundant Layer (Find the single layer with highest similarity to its immediate predecessor)
        layer_to_drop_candidate = None # Index of the layer to drop relative to *current* model's encoder layers (0 to N-1)
        highest_sim_for_candidate = -1.0
        
        num_transformer_layers_in_current_model = sim_matrix.shape[0] - 1 # Total layers in current model's encoder
        
        # Iterate from the second transformer layer (index 1) to the last one
        for j_transformer_idx_current in range(1, num_transformer_layers_in_current_model):
            # The immediate predecessor's index
            i_transformer_idx_current = j_transformer_idx_current - 1
            
            # Convert to matrix indices (0 for InputEmb, 1-indexed for transformer layers)
            i_matrix_idx = i_transformer_idx_current + 1
            j_matrix_idx = j_transformer_idx_current + 1
            
            sim_score = sim_matrix[i_matrix_idx, j_matrix_idx] # Similarity between layer i and layer j

            # We are looking for the layer 'j' (j_transformer_idx_current) that has the highest similarity
            # to its immediate predecessor (i_transformer_idx_current) AND meets the threshold.
            if sim_score > highest_sim_for_candidate:
                layer_to_drop_candidate = j_transformer_idx_current
                highest_sim_for_candidate = sim_score
        
        if layer_to_drop_candidate is None:
            log_message("Stopping iterative pruning early.")
            break

        log_message(f"Identified Transformer Layer {layer_to_drop_candidate} to drop (similarity to predecessor: {highest_sim_for_candidate:.4f}).")
        
        # 3. Drop the layer
        student_model_for_distillation_path = os.path.join(output_base_dir, f"model_iter_{iteration}_dropped_L{layer_to_drop_candidate}")
        
        _drop_single_vit_layer(teacher_model_for_distillation_path, layer_to_drop_candidate, student_model_for_distillation_path)
        
        # Add the dropped layer's index (relative to the current model) to the set
        all_dropped_layers_original_indices.add(layer_to_drop_candidate) 
        
        # 4. Run Distillation Pre-training
        distill_output_dir = os.path.join(output_base_dir, f"distill_logs_iter_{iteration}")
        
        current_teacher_config = AutoConfig.from_pretrained(teacher_model_for_distillation_path)
        current_student_config = AutoConfig.from_pretrained(student_model_for_distillation_path)
        
        teacher_layer_to_mimic = current_teacher_config.num_hidden_layers - 1
        student_layer_to_output = current_student_config.num_hidden_layers - 1
        
        log_message(f"Distillation: Teacher layer {teacher_layer_to_mimic} -> Student layer {student_layer_to_output}.")
        log_message(f"Re-fine-tuning model at: {student_model_for_distillation_path} for {distill_epochs_per_iter} distillation epochs.")
        
        _run_distillation_pretraining(
            student_model_path=student_model_for_distillation_path,
            teacher_model_path=teacher_model_for_distillation_path,
            train_ds=train_ds,
            val_ds=val_ds,
            processor=processor_for_eval,
            id2label=id2label, label2id=label2id,
            distill_epochs=distill_epochs_per_iter,
            train_batch_size=train_batch_size,
            output_dir=distill_output_dir,
            teacher_layer_idx=teacher_layer_to_mimic,
            student_layer_idx=student_layer_to_output,
            learning_rate=distill_learning_rate,
            freeze_student_layers_except_last=freeze_student_layers_except_last_distill
        )
        
        teacher_model_for_distillation_path = distill_output_dir

        current_num_transformer_layers = current_student_config.num_hidden_layers
        log_message(f"Current model now has {current_num_transformer_layers} transformer layers.")

        # 5. Re-fine-tune the newly distilled and pruned model (task-specific fine-tuning)
        refine_output_dir_task = os.path.join(output_base_dir, f"task_fine_tune_logs_iter_{iteration}")
        log_message(f"Task-specific fine-tuning model at: {teacher_model_for_distillation_path} for {refine_epochs_per_iter} epochs.")
        _run_fine_tuning(
            teacher_model_for_distillation_path,
            train_ds, val_ds, processor_for_eval, id2label, label2id, 
            refine_epochs_per_iter, train_batch_size, refine_output_dir_task
        )
        
        teacher_model_for_distillation_path = refine_output_dir_task

        # 6. Evaluate the re-fine-tuned model
        log_message(f"Evaluating re-fine-tuned model at: {teacher_model_for_distillation_path}")
        current_metrics = _evaluate_model(teacher_model_for_distillation_path, test_ds, processor_for_eval, id2label, label2id, eval_batch_size)

        log_message(f"Iteration {iteration} Metrics (after task fine-tuning):")
        log_message(f"  Accuracy: {current_metrics['accuracy']:.4f}")
        log_message(f"  F1 Score: {current_metrics['f1_score']:.4f}")
        log_message(f"  Precision: {current_metrics['precision']:.4f}")
        log_message(f"  Recall: {current_metrics['recall']:.4f}")
        log_message(f"  Classification Report:\n{current_metrics['classification_report']}")
        
    log_message(f"\n{'='*80}\n--- Iteration Layer Dropping Complete ---")
    log_message(f"Final Model Path: {teacher_model_for_distillation_path}")
    log_message(f"Total Layers Dropped (original indices): {sorted(list(all_dropped_layers_original_indices))}")
    log_message(f"Final Model Evaluation (from last iteration):\n  Accuracy: {current_metrics['accuracy']:.4f}\n  F1 Score: {current_metrics['f1_score']:.4f}")


# --- Main Execution (Hardcoded Parameters) ---
if __name__ == "__main__":
    # --- Hardcoded Parameters ---
    INITIAL_MODEL_PATH = "./vit-base-patch16-224/checkpoint-1830" # Path to your initial trained ViT model (e.g., 12 layers)
    DATASET_ID = "taufiktrf/AQUA20" # Hugging Face Hub dataset ID
    OUTPUT_BASE_DIR = "./pruning_run_similarity_based" # Base directory for all results
    TARGET_LAYERS = 6 # Target number of transformer layers (e.g., reduce from 12 to 6)
    DISTILL_EPOCHS_PER_ITER = 2 # Epochs for distillation pre-training in each iteration
    REFINE_EPOCHS_PER_ITER = 2 # Epochs for task-specific fine-tuning in each iteration
    TRAIN_BATCH_SIZE = 32 # Batch size for fine-tuning/distillation
    EVAL_BATCH_SIZE = 32 # Batch size for evaluation
    SIM_MATRIX_BATCH_SIZE = 32 # Batch size for similarity matrix generation
    DISTILL_LEARNING_RATE = 1e-5 # Learning rate for distillation
    FREEZE_STUDENT_LAYERS_EXCEPT_LAST_DISTILL = False # True to only train last layer during distillation
    # ---------------------------

    iterative_vit_pruning(
        initial_model_path=INITIAL_MODEL_PATH,
        dataset_id=DATASET_ID,
        output_base_dir=OUTPUT_BASE_DIR,
        target_layers=TARGET_LAYERS,
        distill_epochs_per_iter=DISTILL_EPOCHS_PER_ITER,
        refine_epochs_per_iter=REFINE_EPOCHS_PER_ITER,
        train_batch_size=TRAIN_BATCH_SIZE,
        eval_batch_size=EVAL_BATCH_SIZE,
        sim_matrix_batch_size=SIM_MATRIX_BATCH_SIZE,
        distill_learning_rate=DISTILL_LEARNING_RATE,
        freeze_student_layers_except_last_distill=FREEZE_STUDENT_LAYERS_EXCEPT_LAST_DISTILL
    )
