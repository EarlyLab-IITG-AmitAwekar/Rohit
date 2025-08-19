from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import numpy as np
import os
import torch
from scipy.stats import mode
from transformers import ViTModel
import torch.nn as nn
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix


class PatchADE20KDataset(Dataset):
    def __init__(self, image_dir, mask_dir, image_size=224, patch_size=16):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.image_size = image_size
        self.patch_size = patch_size
        self.image_files = sorted([f for f in os.listdir(image_dir) if f.endswith(".jpg")])
        self.mask_files = sorted([f for f in os.listdir(mask_dir) if f.endswith(".png")])
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor()
        ])

    def pixel_to_patch_labels(self, mask):
        H, W = mask.shape
        ps = self.patch_size
        H, W = H - H % ps, W - W % ps
        mask = mask[:H, :W]
        reshaped = mask.reshape(H // ps, ps, W // ps, ps)
        reshaped = reshaped.transpose(0, 2, 1, 3).reshape(H // ps, W // ps, -1)
        patch_labels = mode(reshaped, axis=2)[0].squeeze()
        return patch_labels.flatten()

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.image_files[idx])
        mask_path = os.path.join(self.mask_dir, self.mask_files[idx])

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).resize((self.image_size, self.image_size), Image.NEAREST)
        image_tensor = self.transform(image)

        patch_labels = self.pixel_to_patch_labels(np.array(mask))
        patch_labels = torch.tensor(patch_labels, dtype=torch.long)

        return {"pixel_values": image_tensor, "labels": patch_labels}


class ViTPatchClassifier(nn.Module):
    def __init__(self, model_name='google/vit-base-patch16-224', num_classes=150):
        super().__init__()
        self.vit = ViTModel.from_pretrained(model_name, add_pooling_layer=False)
        self.classifier = nn.Linear(self.vit.config.hidden_size, num_classes)

    def forward(self, pixel_values, labels=None):
        outputs = self.vit(pixel_values=pixel_values)
        patch_tokens = outputs.last_hidden_state[:, 1:, :]  # drop CLS token
        logits = self.classifier(patch_tokens)  # (B, 196, num_classes)

        loss = None
        if labels is not None:
            logits = logits.permute(0, 2, 1)  # (B, num_classes, 196)
            labels[labels >= self.classifier.out_features] = -1
            labels[labels < 0] = -1
            loss = nn.functional.cross_entropy(logits, labels, ignore_index=-1)

        return {"loss": loss, "logits": logits}

from transformers import Trainer, TrainingArguments

train_dataset = PatchADE20KDataset(
    image_dir="ADEChallengeData2016/images/training",
    mask_dir="ADEChallengeData2016/annotations/training"
)

valid_dataset = PatchADE20KDataset(
    image_dir="ADEChallengeData2016/images/validation",
    mask_dir="ADEChallengeData2016/annotations/validation"
)

model = ViTPatchClassifier(num_classes=150)

def compute_metrics(eval_preds):
    logits, labels = eval_preds  # logits: (B×P, C), labels: (B×P,)
    
    # Get predicted classes
    preds = np.argmax(logits, axis=1)  # shape: (B×P,)

    # Remove ignore labels
    valid = labels != -1
    labels = labels[valid]
    preds = preds[valid]

    # Safety check
    assert labels.shape == preds.shape, f"Mismatch: {labels.shape} vs {preds.shape}"

    num_classes = 150

    acc = (preds == labels).sum() / len(labels)

    conf = confusion_matrix(labels, preds, labels=np.arange(num_classes))
    intersection = np.diag(conf)
    union = conf.sum(1) + conf.sum(0) - intersection
    iou = intersection / (union + 1e-6)
    miou = np.mean(iou)

    macro_f1 = f1_score(labels, preds, average='macro', zero_division=0)
    precision = precision_score(labels, preds, average='macro', zero_division=0)
    recall = recall_score(labels, preds, average='macro', zero_division=0)

    return {
        "patch_accuracy": acc,
        "mean_iou": miou,
        "macro_f1": macro_f1,
        "macro_precision": precision,
        "macro_recall": recall,
    }

training_args = TrainingArguments(
    output_dir="./vit_patch_ade20k",
    per_device_train_batch_size=32,
    eval_strategy="steps",
    #save_strategy='best',
    num_train_epochs=5,
    logging_steps=10,
    #save_steps=10,
    eval_steps=10,
    save_total_limit=1,
    metric_for_best_model='patch_accuracy',
    remove_unused_columns=False,  # ⚠️ Needed for custom inputs like `pixel_values`
    fp16=True,
    report_to="none",  # disable wandb/huggingface logging
    load_best_model_at_end=True,
    greater_is_better=True,

)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=valid_dataset,
    processing_class=None,  # Not needed for vision models
    compute_metrics=compute_metrics
)

trainer.train()

# Save the best model to disk
trainer.save_model("./saved_models/vit_patch_segmentation-v1")

try:
    metrics = trainer.evaluate()
    print('Metrics: \n',metrics)
except Exception as e:
    print("something wrong with evaluate.: ", e)