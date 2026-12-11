"""
AquaVision Data Preprocessing Utilities
This script provides utilities for data preparation, cleaning, and organization
"""

import os
import sys
import shutil
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
import cv2
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import json
from datetime import datetime
import random

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class DataPreprocessor:
    def __init__(self, dataset_path="dataset", target_size=(224, 224)):
        self.dataset_path = dataset_path
        self.target_size = target_size
        self.disease_path = os.path.join(dataset_path, "disease")
        self.species_path = os.path.join(dataset_path, "species")

    def analyze_dataset(self):
        """Analyze the dataset structure and statistics"""
        print("Analyzing dataset structure...")

        analysis = {
            'timestamp': datetime.now().isoformat(),
            'disease_classes': {},
            'species_classes': {},
            'total_images': 0,
            'image_formats': {},
            'image_sizes': [],
            'corrupted_images': []
        }

        # Analyze disease dataset
        if os.path.exists(self.disease_path):
            print("Analyzing disease dataset...")
            analysis['disease_classes'] = self._analyze_directory(self.disease_path)

        # Analyze species dataset
        if os.path.exists(self.species_path):
            print("Analyzing species dataset...")
            analysis['species_classes'] = self._analyze_directory(self.species_path)

        # Calculate totals
        disease_total = sum(analysis['disease_classes'].values())
        species_total = sum(analysis['species_classes'].values())
        analysis['total_images'] = disease_total + species_total

        # Save analysis report
        report_path = os.path.join(self.dataset_path, 'dataset_analysis.json')
        with open(report_path, 'w') as f:
            json.dump(analysis, f, indent=2)

        # Print summary
        print("\n" + "=" * 50)
        print("DATASET ANALYSIS SUMMARY")
        print("=" * 50)
        print(f"Total Images: {analysis['total_images']}")
        print(f"Disease Classes: {len(analysis['disease_classes'])}")
        print(f"Species Classes: {len(analysis['species_classes'])}")
        print(f"Disease Images: {disease_total}")
        print(f"Species Images: {species_total}")

        if analysis['corrupted_images']:
            print(f"Corrupted Images Found: {len(analysis['corrupted_images'])}")

        return analysis

    def _analyze_directory(self, directory):
        """Analyze a specific directory structure"""
        class_counts = {}

        for root, dirs, files in os.walk(directory):
            if files:  # Only count directories with files
                class_name = os.path.basename(root)
                image_files = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]

                if image_files:
                    class_counts[class_name] = len(image_files)

                    # Sample a few images to check for corruption
                    sample_files = random.sample(image_files, min(5, len(image_files)))
                    for img_file in sample_files:
                        img_path = os.path.join(root, img_file)
                        if not self._is_valid_image(img_path):
                            print(f"Warning: Corrupted image found: {img_path}")

        return class_counts

    def _is_valid_image(self, image_path):
        """Check if an image file is valid and not corrupted"""
        try:
            with Image.open(image_path) as img:
                img.verify()  # This will raise an exception if the image is corrupted
            return True
        except Exception:
            return False

    def clean_dataset(self):
        """Clean the dataset by removing corrupted images and organizing structure"""
        print("Starting dataset cleaning...")

        corrupted_files = []
        processed_count = 0

        # Clean disease dataset
        if os.path.exists(self.disease_path):
            corrupted_files.extend(self._clean_directory(self.disease_path))

        # Clean species dataset
        if os.path.exists(self.species_path):
            corrupted_files.extend(self._clean_directory(self.species_path))

        print(f"Dataset cleaning completed!")
        print(f"Corrupted files removed: {len(corrupted_files)}")

        if corrupted_files:
            # Save list of corrupted files
            corrupted_log = os.path.join(self.dataset_path, 'corrupted_files.txt')
            with open(corrupted_log, 'w') as f:
                for file_path in corrupted_files:
                    f.write(f"{file_path}\n")
            print(f"Corrupted files list saved to: {corrupted_log}")

        return corrupted_files

    def _clean_directory(self, directory):
        """Clean a specific directory"""
        corrupted_files = []

        for root, dirs, files in os.walk(directory):
            image_files = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]

            for img_file in tqdm(image_files, desc=f"Cleaning {os.path.basename(root)}"):
                img_path = os.path.join(root, img_file)

                if not self._is_valid_image(img_path):
                    corrupted_files.append(img_path)
                    os.remove(img_path)
                    print(f"Removed corrupted file: {img_path}")

        return corrupted_files

    def resize_images(self, target_size=None):
        """Resize all images to target size"""
        if target_size is None:
            target_size = self.target_size

        print(f"Resizing images to {target_size}...")

        # Resize disease images
        if os.path.exists(self.disease_path):
            self._resize_directory(self.disease_path, target_size)

        # Resize species images
        if os.path.exists(self.species_path):
            self._resize_directory(self.species_path, target_size)

        print("Image resizing completed!")

    def _resize_directory(self, directory, target_size):
        """Resize images in a specific directory"""
        for root, dirs, files in os.walk(directory):
            image_files = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

            for img_file in tqdm(image_files, desc=f"Resizing {os.path.basename(root)}"):
                img_path = os.path.join(root, img_file)

                try:
                    with Image.open(img_path) as img:
                        # Convert to RGB if necessary
                        if img.mode != 'RGB':
                            img = img.convert('RGB')

                        # Resize image
                        img_resized = img.resize(target_size, Image.Resampling.LANCZOS)

                        # Save resized image
                        img_resized.save(img_path, 'JPEG', quality=95)

                except Exception as e:
                    print(f"Error resizing {img_path}: {str(e)}")

    def augment_minority_classes(self, min_samples=100):
        """Augment minority classes to balance the dataset"""
        print("Augmenting minority classes...")

        # Augment disease dataset
        if os.path.exists(self.disease_path):
            self._augment_directory(self.disease_path, min_samples)

        # Augment species dataset
        if os.path.exists(self.species_path):
            self._augment_directory(self.species_path, min_samples)

        print("Data augmentation completed!")

    def _augment_directory(self, directory, min_samples):
        """Augment images in a specific directory"""
        for class_dir in os.listdir(directory):
            class_path = os.path.join(directory, class_dir)

            if not os.path.isdir(class_path):
                continue

            # Count existing images
            image_files = [f for f in os.listdir(class_path)
                           if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

            current_count = len(image_files)

            if current_count < min_samples:
                needed_samples = min_samples - current_count
                print(f"Augmenting {class_dir}: {current_count} -> {min_samples} images")

                # Generate augmented images
                self._generate_augmented_images(class_path, image_files, needed_samples)

    def _generate_augmented_images(self, class_path, image_files, needed_samples):
        """Generate augmented images for a class"""
        augmentation_count = 0
        if not image_files:
            print(f"⚠️ No images found in {class_path}. Skipping augmentation.")
            return

            # Proceed with augmentation only if there are images

        while augmentation_count < needed_samples:
            # Randomly select an image to augment
            source_image = random.choice(image_files)
            source_path = os.path.join(class_path, source_image)

            try:
                with Image.open(source_path) as img:
                    # Apply random augmentations
                    augmented_img = self._apply_augmentations(img)

                    # Save augmented image
                    aug_filename = f"aug_{augmentation_count}_{source_image}"
                    aug_path = os.path.join(class_path, aug_filename)
                    augmented_img.save(aug_path, 'JPEG', quality=95)

                    augmentation_count += 1

            except Exception as e:
                print(f"Error augmenting {source_path}: {str(e)}")
                continue

    def _apply_augmentations(self, img):
        """Apply random augmentations to an image"""
        # Convert to numpy array for OpenCV operations
        img_array = np.array(img)

        # Random rotation
        if random.random() > 0.5:
            angle = random.uniform(-20, 20)
            img_array = self._rotate_image(img_array, angle)

        # Random horizontal flip
        if random.random() > 0.5:
            img_array = cv2.flip(img_array, 1)

        # Random brightness adjustment
        if random.random() > 0.5:
            brightness_factor = random.uniform(0.8, 1.2)
            img_array = cv2.convertScaleAbs(img_array, alpha=brightness_factor)

        # Random contrast adjustment
        if random.random() > 0.5:
            contrast_factor = random.uniform(0.8, 1.2)
            img_array = cv2.convertScaleAbs(img_array, alpha=contrast_factor)

        # Random noise
        if random.random() > 0.7:
            noise = np.random.normal(0, 10, img_array.shape)
            img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)

        return Image.fromarray(img_array)

    def _rotate_image(self, image, angle):
        """Rotate image by given angle"""
        height, width = image.shape[:2]
        center = (width // 2, height // 2)

        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, rotation_matrix, (width, height))

        return rotated

    def create_train_val_split(self, val_split=0.2, test_split=0.1):
        """Create train/validation/test splits"""
        print("Creating train/validation/test splits...")

        # Create splits for disease dataset
        if os.path.exists(self.disease_path):
            self._create_split_for_directory(self.disease_path, "disease", val_split, test_split)

        # Create splits for species dataset
        if os.path.exists(self.species_path):
            self._create_split_for_directory(self.species_path, "species", val_split, test_split)

        print("Dataset splits created successfully!")

    def _create_split_for_directory(self, directory, dataset_type, val_split, test_split):
        """Create train/val/test splits for a directory"""
        split_dir = os.path.join(self.dataset_path, f"{dataset_type}_split")

        # Create split directories
        train_dir = os.path.join(split_dir, "train")
        val_dir = os.path.join(split_dir, "val")
        test_dir = os.path.join(split_dir, "test")

        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(val_dir, exist_ok=True)
        os.makedirs(test_dir, exist_ok=True)

        # Process each class
        for class_name in os.listdir(directory):
            class_path = os.path.join(directory, class_name)

            if not os.path.isdir(class_path):
                continue

            # Get all image files
            image_files = [f for f in os.listdir(class_path)
                           if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

            if len(image_files) == 0:
                continue

            # Create class directories in split folders
            os.makedirs(os.path.join(train_dir, class_name), exist_ok=True)
            os.makedirs(os.path.join(val_dir, class_name), exist_ok=True)
            os.makedirs(os.path.join(test_dir, class_name), exist_ok=True)

            # Split the files
            train_files, temp_files = train_test_split(
                image_files,
                test_size=(val_split + test_split),
                random_state=42
            )

            if temp_files:
                val_files, test_files = train_test_split(
                    temp_files,
                    test_size=(test_split / (val_split + test_split)),
                    random_state=42
                )
            else:
                val_files, test_files = [], []

            # Copy files to respective directories
            self._copy_files(class_path, train_dir, class_name, train_files)
            self._copy_files(class_path, val_dir, class_name, val_files)
            self._copy_files(class_path, test_dir, class_name, test_files)

            print(f"{class_name}: Train={len(train_files)}, Val={len(val_files)}, Test={len(test_files)}")

    def _copy_files(self, source_dir, dest_base_dir, class_name, file_list):
        """Copy files from source to destination"""
        dest_class_dir = os.path.join(dest_base_dir, class_name)

        for filename in file_list:
            source_path = os.path.join(source_dir, filename)
            dest_path = os.path.join(dest_class_dir, filename)
            shutil.copy2(source_path, dest_path)

    def normalize_filenames(self):
        """Normalize filenames to remove special characters and spaces"""
        print("Normalizing filenames...")

        if os.path.exists(self.disease_path):
            self._normalize_directory_filenames(self.disease_path)

        if os.path.exists(self.species_path):
            self._normalize_directory_filenames(self.species_path)

        print("Filename normalization completed!")

    def _normalize_directory_filenames(self, directory):
        """Normalize filenames in a directory"""
        for root, dirs, files in os.walk(directory):
            for filename in files:
                if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    old_path = os.path.join(root, filename)

                    # Normalize filename
                    new_filename = self._normalize_filename(filename)
                    new_path = os.path.join(root, new_filename)

                    """if old_path != new_path:"""
                    if os.path.exists(new_path):
                        print(f"Skipping (already exists): {new_path}")
                        continue
                    os.rename(old_path, new_path)
                    """os.rename(old_path, new_path)"""

    def _normalize_filename(self, filename):
        """Normalize a single filename"""
        # Get file extension
        name, ext = os.path.splitext(filename)

        # Replace spaces and special characters
        name = name.replace(' ', '_')
        name = ''.join(c for c in name if c.isalnum() or c in ('_', '-'))

        # Convert to lowercase
        name = name.lower()

        return f"{name}{ext.lower()}"

    def generate_dataset_report(self):
        """Generate a comprehensive dataset report"""
        print("Generating dataset report...")

        report = {
            'timestamp': datetime.now().isoformat(),
            'dataset_analysis': self.analyze_dataset(),
            'preprocessing_steps': [
                'Dataset cleaning (corrupted image removal)',
                'Image resizing',
                'Filename normalization',
                'Data augmentation for minority classes',
                'Train/validation/test split creation'
            ],
            'recommendations': []
        }

        # Add recommendations based on analysis
        disease_classes = report['dataset_analysis']['disease_classes']
        species_classes = report['dataset_analysis']['species_classes']

        if disease_classes:
            min_disease_samples = min(disease_classes.values())
            max_disease_samples = max(disease_classes.values())

            if max_disease_samples / min_disease_samples > 5:
                report['recommendations'].append(
                    "Consider additional data augmentation for disease classes with fewer samples"
                )

        if species_classes:
            min_species_samples = min(species_classes.values())
            max_species_samples = max(species_classes.values())

            if max_species_samples / min_species_samples > 5:
                report['recommendations'].append(
                    "Consider additional data augmentation for species classes with fewer samples"
                )

        # Save report
        report_path = os.path.join(self.dataset_path, 'preprocessing_report.json')
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)

        print(f"Dataset report saved to: {report_path}")
        return report


def main():
    """Main preprocessing function"""
    print("=" * 60)
    print("AQUAVISION DATA PREPROCESSING")
    print("=" * 60)

    # Initialize preprocessor
    preprocessor = DataPreprocessor(
        dataset_path="dataset",
        target_size=(224, 224)
    )

    try:
        # Step 1: Analyze dataset
        print("\nStep 1: Analyzing dataset...")
        analysis = preprocessor.analyze_dataset()

        # Step 2: Clean dataset
        print("\nStep 2: Cleaning dataset...")
        corrupted_files = preprocessor.clean_dataset()

        # Step 3: Normalize filenames
        print("\nStep 3: Normalizing filenames...")
        preprocessor.normalize_filenames()

        # Step 4: Resize images
        print("\nStep 4: Resizing images...")
        preprocessor.resize_images()

        # Step 5: Augment minority classes
        print("\nStep 5: Augmenting minority classes...")
        preprocessor.augment_minority_classes(min_samples=150)

        # Step 6: Create train/val/test splits
        print("\nStep 6: Creating dataset splits...")
        preprocessor.create_train_val_split(val_split=0.2, test_split=0.1)

        # Step 7: Generate final report
        print("\nStep 7: Generating final report...")
        report = preprocessor.generate_dataset_report()

        print("\n" + "=" * 60)
        print("DATA PREPROCESSING COMPLETED SUCCESSFULLY!")
        print("=" * 60)

        # Print summary
        print(f"Total images processed: {analysis['total_images']}")
        print(f"Corrupted images removed: {len(corrupted_files)}")
        print(f"Disease classes: {len(analysis['disease_classes'])}")
        print(f"Species classes: {len(analysis['species_classes'])}")

    except Exception as e:
        print(f"Preprocessing failed with error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()