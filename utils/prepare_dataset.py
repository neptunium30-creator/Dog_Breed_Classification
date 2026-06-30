import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split

# Base dataset paths
RAW_DATASET = "dataset/raw"
PROCESSED_DATASET = "dataset/processed"

TRAIN_IMAGES = os.path.join(RAW_DATASET, "train")
LABELS_FILE = os.path.join(RAW_DATASET, "labels.csv")

TRAIN_OUTPUT = os.path.join(PROCESSED_DATASET, "train")
VALID_OUTPUT = os.path.join(PROCESSED_DATASET, "validation")
# Read labels.csv
labels_df = pd.read_csv(LABELS_FILE)

print("Dataset loaded successfully!")
print(labels_df.head())

print("\nDataset Information")
print("-" * 40)

print(f"Total Images : {len(labels_df)}")
print(f"Total Breeds : {labels_df['breed'].nunique()}")

# Create processed dataset folders
os.makedirs(TRAIN_OUTPUT, exist_ok=True)
os.makedirs(VALID_OUTPUT, exist_ok=True)

print("\nProcessed dataset folders created successfully!")

os.makedirs("dataset/processed/train", exist_ok=True)

# Split dataset into train and validation
train_df, valid_df = train_test_split(
    labels_df,
    test_size=0.2,
    random_state=42,
    stratify=labels_df["breed"]
)

print("\nDataset Split")
print("-" * 40)
print(f"Training Images   : {len(train_df)}")
print(f"Validation Images : {len(valid_df)}")

# Create breed folders
breeds = labels_df["breed"].unique()

for breed in breeds:
    os.makedirs(os.path.join(TRAIN_OUTPUT, breed), exist_ok=True)
    os.makedirs(os.path.join(VALID_OUTPUT, breed), exist_ok=True)

print(f"\nCreated {len(breeds)} breed folders in train and validation.")

def copy_images(dataframe, destination_folder):
    """
    Copy images into breed-specific folders.
    """

    total_images = len(dataframe)

    for index, row in dataframe.iterrows():

        image_name = row["id"] + ".jpg"
        breed = row["breed"]

        source = os.path.join(TRAIN_IMAGES, image_name)
        destination = os.path.join(
            destination_folder,
            breed,
            image_name
        )

        shutil.copy2(source, destination)

        if (index + 1) % 1000 == 0 or (index + 1) == total_images:
            print(f"Copied {index + 1}/{total_images} images...")

print("\nCopying training images...")
copy_images(train_df, TRAIN_OUTPUT)

print("\nCopying validation images...")
copy_images(valid_df, VALID_OUTPUT)

print("\nDataset preparation completed successfully!")