from datasets import load_from_disk
import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Load the processed dataset
dataset = load_from_disk('./underwater-image/hf_dataset')

test_ds = dataset["test"]

print(test_ds)

from torchvision.transforms import (
    CenterCrop,
    Compose,
    Normalize,
    RandomHorizontalFlip,
    RandomResizedCrop,
    ToTensor,
    Resize,
)

from transformers import ViTImageProcessor, ViTForImageClassification, ViTImageProcessor, Trainer, TrainingArguments

model_path = './output-models/checkpoint-614/'

id2label = {id: label for id, label in enumerate(test_ds.features["label"].names)}
label2id = {label: id for id, label in id2label.items()}
id2label, id2label[test_ds[0]["label"]]


model = ViTForImageClassification.from_pretrained(
    model_path,
    num_labels=len(id2label),
    id2label=id2label,
    label2id=label2id
)

print("loaded model from:", model_path)

# Load the processor
processor = ViTImageProcessor.from_pretrained(model_path)
print('Loaded processor from:', model_path)

# define test transformations
image_mean, image_std = processor.image_mean, processor.image_std
size = processor.size["height"]

# Normalizes the image pixels by subtracting the mean and dividing by the std from the pretrained model configurations
normalize = Normalize(mean=image_mean, std=image_std)

test_transforms = Compose(
    [
        Resize(size),
        CenterCrop(size),
        ToTensor(),
        normalize,
    ]
)

def apply_test_transforms(examples):
    examples["pixel_values"] = [test_transforms(image.convert("RGB")) for image in examples["image"]]
    return examples

test_ds.set_transform(apply_test_transforms)

def collate_fn(examples):
    # Stacks the pixel values of all examples into a single tensor and collects labels into a tensor
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    labels = torch.tensor([example["label"] for example in examples])
    return {"pixel_values": pixel_values, "labels": labels}


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    # calculate metrics
    accuracy = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average='weighted')
    precision = precision_score(labels, predictions, average='weighted', zero_division=0)
    recall = recall_score(labels, predictions, average='weighted', zero_division=0)
    cr = classification_report(labels, predictions)
    cm = confusion_matrix(labels, predictions)
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=range(1, 9), yticklabels=range(1, 9))
    plt.xlabel("Predicted Reason ID")
    plt.ylabel("True Reason ID")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300)

    return {'accuracy': accuracy, 'precision':precision, 'recall':recall, 'f1':f1, 'report': cr}


eval_args = TrainingArguments(
    output_dir="./eval_output",
  per_device_train_batch_size=16,
  report_to='none',
)

trainer = Trainer(
    model,
    eval_args,
    eval_dataset=test_ds,
    data_collator=collate_fn,
    tokenizer=processor,
    compute_metrics=compute_metrics
)

# perform Evaluation
print('\nStarting Eval on test dataset...')
metrics = trainer.evaluate()

print(metrics)