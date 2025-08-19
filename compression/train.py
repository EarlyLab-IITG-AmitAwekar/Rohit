from datasets import load_dataset

# Load the dataset
dataset = load_dataset("taufiktrf/AQUA20")
# print(dataset)

train_ds = dataset["train"]
test_ds = dataset["test"]

id2label = {id: label for id, label in enumerate(train_ds.features["label"].names)}
label2id = {label: id for id, label in id2label.items()}
id2label, id2label[train_ds[0]["label"]]
# print(id2label)

from transformers import ViTImageProcessor, ViTForImageClassification

# model_name = "google/vit-base-patch16-224"
model_name = 'compressed-models/vit-base-patch16-224/'

processor = ViTImageProcessor.from_pretrained(model_name)
# print(processor)

from torchvision.transforms import (
    CenterCrop,
    Compose,
    Normalize,
    RandomHorizontalFlip,
    RandomResizedCrop,
    ToTensor,
    Resize,
)

# Get configurations from ViT processor
image_mean, image_std = processor.image_mean, processor.image_std
size = processor.size["height"]

# Normalizes the image pixels by subtracting the mean and dividing by the std from the pretrained model configurations
normalize = Normalize(mean=image_mean, std=image_std)

# Compose: Combines a series of image transformations into one pipeline.
train_transforms = Compose(
    [
        RandomResizedCrop(size),
        RandomHorizontalFlip(),
        ToTensor(),
        normalize,
    ]
)
val_transforms = Compose(
    [
        Resize(size),
        CenterCrop(size),
        ToTensor(),
        normalize,
    ]
)
test_transforms = Compose(
    [
        Resize(size),
        CenterCrop(size),
        ToTensor(),
        normalize,
    ]
)


def apply_train_transforms(examples):
    examples["pixel_values"] = [train_transforms(image.convert("RGB")) for image in examples["image"]]
    return examples


def apply_test_transforms(examples):
    examples["pixel_values"] = [val_transforms(image.convert("RGB")) for image in examples["image"]]
    return examples

train_ds.set_transform(apply_train_transforms)
test_ds.set_transform(apply_test_transforms)


import torch
from torch.utils.data import DataLoader

def collate_fn(examples):
    # Stacks the pixel values of all examples into a single tensor and collects labels into a tensor
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    labels = torch.tensor([example["label"] for example in examples])
    return {"pixel_values": pixel_values, "labels": labels}

from transformers import TrainingArguments, Trainer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import numpy as np

labels  = dataset['train'].features['label'].names

model = ViTForImageClassification.from_pretrained(
    model_name,
    num_labels = len(labels),
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True
)

def compute_metrics(eval_pred):
    """Computes accuracy and F1-score from model predictions."""
    # eval_pred is a tuple containing logits and labels
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    # 2. Calculate metrics
    accuracy = accuracy_score(y_true=labels, y_pred=predictions)
    f1 = f1_score(y_true=labels, y_pred=predictions, average='weighted')
    precision = precision_score(y_true=labels, y_pred=predictions, average='weighted')
    recall = recall_score(y_pred=predictions, y_true=labels, average='weighted')

    return {"accuracy": accuracy, "f1": f1, 'precision':precision, 'recall':recall}

train_args = TrainingArguments(
    output_dir=model_name,
  per_device_train_batch_size=32,
  eval_strategy="steps",
  save_strategy='best',
  num_train_epochs=2,
  fp16=True,
  save_steps=10,
  eval_steps=10,
  logging_steps=10,
  learning_rate=2e-4,
  save_total_limit=1,
  metric_for_best_model="f1",
  remove_unused_columns=False,
  push_to_hub=False,
  report_to='none',
  load_best_model_at_end=True,
)



trainer = Trainer(
    model,
    train_args,
    train_dataset=train_ds,
    eval_dataset=test_ds,
    data_collator=collate_fn,
    tokenizer=processor,
    compute_metrics=compute_metrics

)
trainer.train()

try:
    metrics = trainer.evaluate()
    print('Metrics: \n',metrics)
except Exception as e:
    print("something wrong with evaluate.: ", e)