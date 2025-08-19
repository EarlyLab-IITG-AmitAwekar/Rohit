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
)
from datasets import load_dataset, DatasetDict, ClassLabel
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


class ViTPruningPipeline:
    def __init__(self,
                 initial_model_path: str,
                 dataset_id: str,
                 output_base_dir: str,
                 target_layers: int = 6,
                 distill_epochs_per_iter: int = 3,
                 refine_epochs_per_iter: int = 2,
                 train_batch_size: int = 16,
                 eval_batch_size: int = 32,
                 distill_learning_rate: float = 1e-5,
                 freeze_student_layers_except_last_distill: bool = False,
                 layers_to_drop_indices: list = None):
        
        self.initial_model_path = initial_model_path
        self.dataset_id = dataset_id
        self.output_base_dir = output_base_dir
        self.target_layers = target_layers
        self.distill_epochs_per_iter = distill_epochs_per_iter
        self.refine_epochs_per_iter = refine_epochs_per_iter
        self.train_batch_size = train_batch_size
        self.eval_batch_size = eval_batch_size
        self.distill_learning_rate = distill_learning_rate
        self.freeze_student_layers_except_last_distill = freeze_student_layers_except_last_distill
        self.layers_to_drop_indices = layers_to_drop_indices

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        os.makedirs(self.output_base_dir, exist_ok=True)

        self._load_dataset_and_labels()
        self._initialize_models_and_paths()

        self.all_dropped_layers_original_indices = set()
        self.iteration = 0
        
        initial_config = AutoConfig.from_pretrained(self.teacher_model_for_distillation_path)
        initial_num_transformer_layers = initial_config.num_hidden_layers

        if self.layers_to_drop_indices is None:
            self.layers_to_drop_sequence = []
            for _ in range(initial_num_transformer_layers - self.target_layers):
                self.layers_to_drop_sequence.append(initial_num_transformer_layers - 1 - len(self.layers_to_drop_sequence))
            self.layers_to_drop_sequence = sorted(self.layers_to_drop_sequence, reverse=False)
            print(f"Pruning strategy: Auto-dropping layers with indices (relative to current model): {self.layers_to_drop_sequence}")
        else:
            self.layers_to_drop_sequence = sorted(list(set(self.layers_to_drop_indices)), reverse=False)
            
            if len(self.layers_to_drop_sequence) != (initial_num_transformer_layers - self.target_layers):
                print(f"WARNING: Number of specific layers to drop ({len(self.layers_to_drop_sequence)}) "
                      f"does not match the difference between initial and target layers "
                      f"({initial_num_transformer_layers - self.target_layers}). "
                      f"The process will attempt to drop all specified layers, but might not reach exactly TARGET_LAYERS "
                      f"or might stop early if layers are exhausted.")
            print(f"Pruning strategy: Dropping specific layers with indices (relative to original model): {self.layers_to_drop_sequence}")

        self.layers_removed_count = 0

    def _load_dataset_and_labels(self):
        try:
            dataset_dict = load_dataset(self.dataset_id)
            self.train_ds = dataset_dict['train']
            self.val_ds = dataset_dict['validation'] if 'validation' in dataset_dict else dataset_dict['test']
            self.test_ds = dataset_dict['test']
            
            self.id2label = {}
            if 'label' in self.train_ds.features and isinstance(self.train_ds.features['label'], ClassLabel):
                self.id2label = {i: name for i, name in enumerate(self.train_ds.features['label'].names)}
            else:
                all_labels_in_dataset = np.unique(self.train_ds['label']).tolist() + \
                                        np.unique(self.val_ds['label']).tolist() + \
                                        np.unique(self.test_ds['label']).tolist()
                unique_sorted_labels = sorted(list(set(all_labels_in_dataset)))
                self.id2label = {i: f'class_{unique_sorted_labels[i]}' for i in range(len(unique_sorted_labels))}
                print(f"WARNING: Inferred id2label from unique labels in dataset: {self.id2label}. Please verify this is correct.")
            
            self.label2id = {v: k for k, v in self.id2label.items()}

        except Exception as e:
            print(f"Error loading dataset from Hugging Face Hub '{self.dataset_id}': {e}")
            print("Please ensure the dataset ID is correct and has 'train', 'validation'/'test' splits, and 'label' column.")
            raise

    def _initialize_models_and_paths(self):
        self.teacher_model_for_distillation_path = os.path.join(self.output_base_dir, "model_iter_0_original")
        if os.path.exists(self.teacher_model_for_distillation_path):
            shutil.rmtree(self.teacher_model_for_distillation_path)
        shutil.copytree(self.initial_model_path, self.teacher_model_for_distillation_path)

        self.processor_for_eval = ViTImageProcessor.from_pretrained(self.teacher_model_for_distillation_path)

        initial_config = AutoConfig.from_pretrained(self.teacher_model_for_distillation_path)
        self.current_num_transformer_layers = initial_config.num_hidden_layers

    def _drop_single_vit_layer(self, source_model_path: str, layer_to_drop_idx: int, dest_model_path: str):
        current_config = AutoConfig.from_pretrained(source_model_path)
        original_num_transformer_layers = current_config.num_hidden_layers
        
        if not (0 <= layer_to_drop_idx < original_num_transformer_layers):
            raise ValueError(f"Layer to drop index {layer_to_drop_idx} out of bounds for a model with {original_num_transformer_layers} layers.")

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
        
    def _run_distillation(self,
                          student_model_path: str,
                          teacher_model_path: str,
                          output_dir: str,
                          teacher_layer_idx: int, # Added parameter
                          student_layer_idx: int): # Added parameter
        
        teacher_config = AutoConfig.from_pretrained(teacher_model_path)
        teacher_config.output_hidden_states = True
        teacher_model = _ViTEmbeddingModelAllTokens.from_pretrained(teacher_model_path, config=teacher_config)
        teacher_model.to(self.device)
        teacher_model.eval()
        
        student_config = AutoConfig.from_pretrained(student_model_path)
        student_config.output_hidden_states = True
        student_model = ViTForImageClassification.from_pretrained(student_model_path, config=student_config)
        student_model.to(self.device)
        student_model.train()

        if self.freeze_student_layers_except_last_distill:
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
            lr=self.distill_learning_rate
        )
        loss_fn = nn.MSELoss()

        processor_for_transforms = ViTImageProcessor.from_pretrained(student_model_path)
        image_mean, image_std = processor_for_transforms.image_mean, processor_for_transforms.image_std
        processor_size = processor_for_transforms.size["height"]

        self.train_ds.set_transform(
            lambda examples: _apply_vit_transforms(examples, processor_size, image_mean, image_std, is_training=True)
        )
        self.val_ds.set_transform(
            lambda examples: _apply_vit_transforms(examples, processor_size, image_mean, image_std, is_training=False)
        )

        train_dataloader = DataLoader(self.train_ds, batch_size=self.train_batch_size, shuffle=True, collate_fn=_collate_fn)
        val_dataloader = DataLoader(self.val_ds, batch_size=self.train_batch_size, shuffle=False, collate_fn=_collate_fn)

        best_val_distill_loss = float('inf')
        
        for epoch in range(self.distill_epochs_per_iter):
            student_model.train()
            total_train_loss = 0.0
            optimizer.zero_grad()

            for batch_idx, batch in enumerate(tqdm(train_dataloader, desc=f"Distill Epoch {epoch+1} Train")):
                pixel_values = batch['pixel_values'].to(self.device)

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
                    pixel_values = batch['pixel_values'].to(self.device)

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

    def _run_task_fine_tuning(self, model_path: str, output_dir: str):
        
        model = ViTForImageClassification.from_pretrained(
            model_path,
            num_labels=len(self.id2label),
            id2label=self.id2label,
            label2id=self.label2id,
            ignore_mismatched_sizes=True
        )

        image_mean, image_std = self.processor_for_eval.image_mean, self.processor_for_eval.image_std
        processor_size = self.processor_for_eval.size["height"]
        self.train_ds.set_transform(
            lambda examples: _apply_vit_transforms(examples, processor_size, image_mean, image_std, is_training=True)
        )
        self.val_ds.set_transform(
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
            per_device_train_batch_size=self.train_batch_size,
            eval_strategy="epoch",
            num_train_epochs=self.refine_epochs_per_iter,
            fp16=True,
            save_strategy="epoch",
            save_total_limit=1,
            load_best_model_at_end=True,
            metric_for_best_model="accuracy",
            greater_is_better=True,
            logging_steps=10,
            remove_unused_columns=False,
            report_to="none",
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=self.train_ds,
            eval_dataset=self.val_ds,
            data_collator=_collate_fn,
            tokenizer=self.processor_for_eval,
            compute_metrics=compute_metrics,
        )
        trainer.train()

        trainer.save_model(output_dir)

    def _evaluate_model(self, model_path: str, eval_ds: Dataset) -> dict:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        model = ViTForImageClassification.from_pretrained(
            model_path,
            num_labels=len(self.id2label),
            id2label=self.id2label,
            label2id=self.label2id,
            ignore_mismatched_sizes=True
        )
        model.to(device)
        model.eval()

        image_mean, image_std = self.processor_for_eval.image_mean, self.processor_for_eval.image_mean
        processor_size = self.processor_for_eval.size["height"]
        eval_ds.set_transform(
            lambda examples: _apply_vit_transforms(examples, processor_size, image_mean, image_std, is_training=False)
        )

        dataloader = DataLoader(eval_ds, batch_size=self.eval_batch_size, shuffle=False, collate_fn=_collate_fn)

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

        unique_true_labels_observed = np.unique(all_true_labels).tolist()
        unique_predictions_observed = np.unique(all_predictions).tolist()
        
        all_observed_labels = sorted(list(set(unique_true_labels_observed + unique_predictions_observed)))

        report_target_names = []
        for label_id in all_observed_labels:
            if label_id in self.id2label:
                report_target_names.append(self.id2label[label_id])
            else:
                report_target_names.append(f'class_{label_id}_UNKNOWN')
                print(f"WARNING: Label ID {label_id} found in data/predictions but not in id2label. Using fallback name.")
        
        accuracy = accuracy_score(all_true_labels, all_predictions)
        f1 = f1_score(all_true_labels, all_predictions, average='weighted')
        precision = precision_score(all_true_labels, all_predictions, average='weighted', zero_division=0)
        recall = recall_score(all_true_labels, all_predictions, average='weighted', zero_division=0)
        
        report = classification_report(all_true_labels, all_predictions, target_names=report_target_names, zero_division=0)

        return {
            "accuracy": accuracy,
            "f1_score": f1,
            "precision": precision,
            "recall": recall,
            "classification_report": report,
        }

    def run_pruning_pipeline(self):
        print("\n--- Calculating Baseline Accuracy (Initial Model) ---")
        baseline_metrics = self._evaluate_model(
            self.teacher_model_for_distillation_path, self.test_ds
        )
        
        self.current_metrics = baseline_metrics
        
        print(f"Initial Model Baseline Accuracy: {baseline_metrics['accuracy']:.4f}")
        print(f"Initial Model F1 Score: {baseline_metrics['f1_score']:.4f}")
        print(f"Initial Model Classification Report:\n{baseline_metrics['classification_report']}")
        
        while self.current_num_transformer_layers > self.target_layers and self.layers_to_drop_sequence:
            self.iteration += 1
            print(f"\n{'='*80}\n--- Iteration {self.iteration}: Current layers: {self.current_num_transformer_layers}. Target: {self.target_layers} ---")
            print(f"Layers dropped so far (original indices): {sorted(list(self.all_dropped_layers_original_indices))}")
            
            original_layer_index_to_drop = self.layers_to_drop_sequence.pop(0) 
            
            layer_to_drop_candidate_in_current_model = original_layer_index_to_drop - self.layers_removed_count
            
            if not (0 <= layer_to_drop_candidate_in_current_model < self.current_num_transformer_layers):
                print(f"ERROR: Calculated layer index to drop ({layer_to_drop_candidate_in_current_model}) "
                                  f"is out of bounds for current model with {self.current_num_transformer_layers} layers. "
                                  f"Original index was {original_layer_index_to_drop}. This indicates a logic error or invalid input sequence.")
                break

            print(f"Dropping Original Transformer Layer (index): {original_layer_index_to_drop} "
                              f"(Current model index: {layer_to_drop_candidate_in_current_model}).")
            
            student_model_for_distillation_path = os.path.join(self.output_base_dir, f"model_iter_{self.iteration}_dropped_L{original_layer_index_to_drop}")
            
            self._drop_single_vit_layer(self.teacher_model_for_distillation_path, layer_to_drop_candidate_in_current_model, student_model_for_distillation_path)
            
            self.all_dropped_layers_original_indices.add(original_layer_index_to_drop)
            self.layers_removed_count += 1
            
            distill_output_dir = os.path.join(self.output_base_dir, f"distill_logs_iter_{self.iteration}")
            
            current_teacher_config = AutoConfig.from_pretrained(self.teacher_model_for_distillation_path)
            current_student_config = AutoConfig.from_pretrained(student_model_for_distillation_path)
            
            teacher_layer_to_mimic = current_teacher_config.num_hidden_layers - 1
            student_layer_to_output = current_student_config.num_hidden_layers - 1
            
            print(f"Distillation: Teacher layer {teacher_layer_to_mimic} -> Student layer {student_layer_to_output}.")
            print(f"Re-fine-tuning model at: {student_model_for_distillation_path} for {self.distill_epochs_per_iter} distillation epochs.")
            
            self._run_distillation(
                student_model_path=student_model_for_distillation_path,
                teacher_model_path=self.teacher_model_for_distillation_path,
                output_dir=distill_output_dir,
                teacher_layer_idx=teacher_layer_to_mimic,
                student_layer_idx=student_layer_to_output
            )
            
            self.teacher_model_for_distillation_path = distill_output_dir

            self.current_num_transformer_layers = current_student_config.num_hidden_layers
            print(f"Current model now has {self.current_num_transformer_layers} transformer layers.")

            refine_output_dir_task = os.path.join(self.output_base_dir, f"task_fine_tune_logs_iter_{self.iteration}")
            print(f"Task-specific fine-tuning model at: {self.teacher_model_for_distillation_path} for {self.refine_epochs_per_iter} epochs.")
            self._run_task_fine_tuning(
                self.teacher_model_for_distillation_path,
                output_dir=refine_output_dir_task
            )
            
            self.teacher_model_for_distillation_path = refine_output_dir_task

            print(f"Evaluating re-fine-tuned model at: {self.teacher_model_for_distillation_path}")
            self.current_metrics = self._evaluate_model(self.teacher_model_for_distillation_path, self.test_ds)

            print(f"Iteration {self.iteration} Metrics (after task fine-tuning):")
            print(f"  Accuracy: {self.current_metrics['accuracy']:.4f}")
            print(f"  F1 Score: {self.current_metrics['f1_score']:.4f}")
            print(f"  Precision: {self.current_metrics['precision']:.4f}")
            print(f"  Recall: {self.current_metrics['recall']:.4f}")
            print(f"  Classification Report:\n{self.current_metrics['classification_report']}")
            
        print(f"\n{'='*80}\n--- Iteration Layer Dropping Complete ---")
        print(f"Final Model Path: {self.teacher_model_for_distillation_path}")
        print(f"Total Layers Dropped (original indices): {sorted(list(self.all_dropped_layers_original_indices))}")
        print(f"Final Model Evaluation (from last iteration):\n  Accuracy: {self.current_metrics['accuracy']:.4f}\n  F1 Score: {self.current_metrics['f1_score']:.4f}")


# --- Main Execution (Hardcoded Parameters) ---
if __name__ == "__main__":
    # --- Hardcoded Parameters ---
    INITIAL_MODEL_PATH = "./vit-base-patch16-224" # Path to your initial trained ViT model (e.g., 12 layers)
    DATASET_ID = "taufiktrf/AQUA20" # Hugging Face Hub dataset ID
    OUTPUT_BASE_DIR = "./pruning_run_alternate_layers1" # Base directory for all results
    TARGET_LAYERS = 6 # Target number of transformer layers (e.g., reduce from 12 to 6)
    DISTILL_EPOCHS_PER_ITER = 2 # Epochs for distillation pre-training in each iteration
    REFINE_EPOCHS_PER_ITER = 2 # Epochs for task-specific fine-tuning in each iteration
    TRAIN_BATCH_SIZE = 32 # Batch size for fine-tuning/distillation
    EVAL_BATCH_SIZE = 32 # Batch size for evaluation
    DISTILL_LEARNING_RATE = 1e-5 # Learning rate for distillation
    FREEZE_STUDENT_LAYERS_EXCEPT_LAST_DISTILL = False # True to only train last layer during distillation
    
    # --- NEW: Specific layers to drop (0-indexed relative to ORIGINAL model) ---
    # User wants to drop layers 2, 4, 6, 8, 10, 12 (assuming 1-indexed from query)
    # Converting to 0-indexed transformer layers: [1, 3, 5, 7, 9, 11]
    # These indices are relative to the ORIGINAL 12-layer model.
    # They will be dropped in ascending order: [1, 3, 5, 7, 9, 11]
    SPECIFIC_LAYERS_TO_DROP_INDICES = [1, 3, 5, 7, 9, 11] 
    # ---------------------------

    pruning_pipeline = ViTPruningPipeline(
        initial_model_path=INITIAL_MODEL_PATH,
        dataset_id=DATASET_ID,
        output_base_dir=OUTPUT_BASE_DIR,
        target_layers=TARGET_LAYERS,
        distill_epochs_per_iter=DISTILL_EPOCHS_PER_ITER,
        refine_epochs_per_iter=REFINE_EPOCHS_PER_ITER,
        train_batch_size=TRAIN_BATCH_SIZE,
        eval_batch_size=EVAL_BATCH_SIZE,
        distill_learning_rate=DISTILL_LEARNING_RATE,
        freeze_student_layers_except_last_distill=FREEZE_STUDENT_LAYERS_EXCEPT_LAST_DISTILL,
        layers_to_drop_indices=SPECIFIC_LAYERS_TO_DROP_INDICES # Pass the specific list
    )

    pruning_pipeline.run_pruning_pipeline()
