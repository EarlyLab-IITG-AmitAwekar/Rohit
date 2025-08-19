import numpy as np
import matplotlib.pyplot as plt
import os
from glob import glob
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split # To split training data for validation
from datasets import Dataset, DatasetDict, ClassLabel, Features, Value
from PIL import Image as PILImage
from datasets.features import Image


# --- 1. Load Data Paths ---
train_files = glob('./underwater-image/underwater_imagenet/train/*.jpg')
test_files = glob('./underwater-image/underwater_imagenet/test/*.jpg')

print(f"Found {len(train_files)} training images.")
print(f"Found {len(test_files)} test images.")
print("Sample train:", train_files[:3])
print("Sample test:", test_files[:3])


# --- 2. Extract Labels ---
def get_label_from_path(file_path):
  """Extracts the class label (nXXXX) from the filename."""
  return os.path.basename(file_path).split('_')[0]


#train_files = train_files[:100]
#test_files = test_files[:100]

# --- 3. Create Label Mapping ---
train_labels_str = [get_label_from_path(p) for p in train_files]
test_labels_str = [get_label_from_path(p) for p in test_files]


# Find unique labels and fit LabelEncoder
all_labels_str = sorted(list(set(train_labels_str + test_labels_str)))
label_encoder = LabelEncoder()
label_encoder.fit(all_labels_str)

#class_label = ClassLabel(names=list(label_encoder.classes_))



# Transform string labels to integer indices
train_labels = label_encoder.transform(train_labels_str)
test_labels = label_encoder.transform(test_labels_str)

num_classes = len(label_encoder.classes_)
print(f"\nFound {num_classes} unique classes:")
for i, class_name in enumerate(label_encoder.classes_):
    print(f" - {class_name} -> {i}")


train_files, val_files, train_labels, val_labels = train_test_split(
    train_files, train_labels, test_size=0.2, random_state=42, stratify=train_labels
)

print(f"\nSplit training data into {len(train_files)} train and {len(val_files)} validation samples.")
    

print(train_labels.shape, val_labels.shape, test_labels.shape)

# Helper function to load image from file path
def load_image(example):
    example['image'] = PILImage.open(example['image_path']).convert("RGB")
    return example
    
    
# Prepare data as lists of dicts
train_data = [{'image_path': path, 'label': label} for path, label in zip(train_files, train_labels)]
val_data = [{'image_path': path, 'label': label} for path, label in zip(val_files, val_labels)]
test_data = [{'image_path': path, 'label': label} for path, label in zip(test_files, test_labels)]

print(len(train_data), len(val_data), len(test_data))

# Convert to Hugging Face Dataset
train_ds = Dataset.from_list(train_data)
val_ds = Dataset.from_list(val_data)
test_ds = Dataset.from_list(test_data)


# Map to load actual image objects
train_ds = train_ds.map(load_image)
val_ds = val_ds.map(load_image)
test_ds = test_ds.map(load_image)


# Combine into a DatasetDict
hf_dataset = DatasetDict({
    'train': train_ds,
    'val' : val_ds,
    'test': test_ds
})

class_label = ClassLabel(names=list(label_encoder.classes_))

features = Features({
    'image_path': Value("string"),  # ✅ this is correct now
    'label': ClassLabel(names=list(label_encoder.classes_)),
    'image': Image()
})

# Now, apply the cast for each split in the dataset
hf_dataset = DatasetDict({
    split: ds.cast(features)
    for split, ds in hf_dataset.items()
})

# Check the structure
print(hf_dataset)
print(hf_dataset['train'][0])

hf_dataset.save_to_disk('./underwater-image/hf_dataset')
