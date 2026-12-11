"""
AquaVision Fish Species Classification Model Training Script
This script trains a CNN model to classify fish species using transfer learning


import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import MODEL_CONFIG


class SpeciesModelTrainer:
    def __init__(self, data_dir, model_save_path, img_size=(224, 224), batch_size=32):
        self.data_dir = data_dir
        self.model_save_path = model_save_path
        self.img_size = img_size
        self.batch_size = batch_size
        self.model = None
        self.history = None
        self.class_names = None

    def create_model(self, num_classes):

        print("Creating species classification model...")

        # Load pre-trained EfficientNetB0 model
        base_model = EfficientNetB0(
            weights='imagenet',
            include_top=False,
            input_shape=(*self.img_size, 3)
        )

        # Freeze base model layers initially
        base_model.trainable = False

        # Add custom classification head
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = BatchNormalization()(x)
        x = Dense(512, activation='relu')(x)
        x = Dropout(0.5)(x)
        x = Dense(256, activation='relu')(x)
        x = Dropout(0.3)(x)
        x = Dense(128, activation='relu')(x)
        x = Dropout(0.2)(x)
        predictions = Dense(num_classes, activation='softmax')(x)

        model = Model(inputs=base_model.input, outputs=predictions)

        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        self.model = model
        return model

    def prepare_data(self):

        print("Preparing species data generators...")

        # More aggressive data augmentation for species classification
        train_datagen = ImageDataGenerator(
            rescale=1. / 255,
            rotation_range=30,
            width_shift_range=0.25,
            height_shift_range=0.25,
            horizontal_flip=True,
            vertical_flip=False,
            zoom_range=0.25,
            shear_range=0.15,
            brightness_range=[0.8, 1.2],
            fill_mode='nearest',
            validation_split=0.2
        )

        # Only rescaling for validation
        val_datagen = ImageDataGenerator(
            rescale=1. / 255,
            validation_split=0.2
        )

        # Create generators
        train_generator = train_datagen.flow_from_directory(
            self.data_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='training',
            shuffle=True
        )

        validation_generator = val_datagen.flow_from_directory(
            self.data_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='validation',
            shuffle=False
        )

        self.class_names = list(train_generator.class_indices.keys())
        print(f"Found {len(self.class_names)} species: {self.class_names}")

        return train_generator, validation_generator

    def train_model(self, epochs=10):

        print("Starting species model training...")

        # Prepare data
        train_gen, val_gen = self.prepare_data()

        # Create model
        num_classes = len(self.class_names)
        self.create_model(num_classes)

        # Define callbacks
        callbacks = [
            ModelCheckpoint(
                self.model_save_path,
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1,
                save_weights_only=False
            ),
            EarlyStopping(
                monitor='val_loss',
                patience=12,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.3,
                patience=6,
                min_lr=0.00001,
                verbose=1
            )
        ]

        # Train model
        self.history = self.model.fit(
            train_gen,
            epochs=epochs,
            validation_data=val_gen,
            callbacks=callbacks,
            verbose=1
        )

        # Save class indices
        class_indices_path = self.model_save_path.replace('.h5', '_species_indices.npy')
        np.save(class_indices_path, train_gen.class_indices)

        print(f"Species model saved to: {self.model_save_path}")
        print(f"Species indices saved to: {class_indices_path}")

        return self.history

    def create_species_specific_augmentation(self):

        return ImageDataGenerator(
            rescale=1. / 255,
            rotation_range=25,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            zoom_range=0.2,
            shear_range=0.1,
            brightness_range=[0.9, 1.1],
            channel_shift_range=0.1,
            fill_mode='nearest'
        )

    def evaluate_model(self, test_dir=None):

        if self.model is None:
            print("No model found. Please train the model first.")
            return

        print("Evaluating species model...")

        # Use validation data if no test directory provided
        if test_dir is None:
            test_dir = self.data_dir

        # Create test data generator
        test_datagen = ImageDataGenerator(rescale=1. / 255)
        test_generator = test_datagen.flow_from_directory(
            test_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=False
        )

        # Evaluate
        test_loss, test_accuracy = self.model.evaluate(test_generator, verbose=0)
        print(f"Species Test Accuracy: {test_accuracy:.4f}")
        print(f"Species Test Loss: {test_loss:.4f}")

        # Generate predictions for classification report
        predictions = self.model.predict(test_generator, verbose=0)
        predicted_classes = np.argmax(predictions, axis=1)
        true_classes = test_generator.classes

        # Classification report
        class_names = list(test_generator.class_indices.keys())
        report = classification_report(
            true_classes,
            predicted_classes,
            target_names=class_names,
            digits=4
        )
        print("\nSpecies Classification Report:")
        print(report)

        # Confusion matrix
        cm = confusion_matrix(true_classes, predicted_classes)
        self.plot_confusion_matrix(cm, class_names)

        # Save evaluation results
        eval_results = {
            'test_accuracy': float(test_accuracy),
            'test_loss': float(test_loss),
            'classification_report': report,
            'timestamp': datetime.now().isoformat()
        }

        eval_path = self.model_save_path.replace('.h5', '_evaluation.json')
        with open(eval_path, 'w') as f:
            json.dump(eval_results, f, indent=2)

        return test_accuracy, test_loss

    def plot_training_history(self):

        if self.history is None:
            print("No training history found.")
            return

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

        # Plot accuracy
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy', linewidth=2)
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
        ax1.set_title('Species Model Accuracy', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Plot loss
        ax2.plot(self.history.history['loss'], label='Training Loss', linewidth=2)
        ax2.plot(self.history.history['val_loss'], label='Validation Loss', linewidth=2)
        ax2.set_title('Species Model Loss', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('species_training_history.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_confusion_matrix(self, cm, class_names):

        plt.figure(figsize=(12, 10))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Greens',
            xticklabels=class_names,
            yticklabels=class_names,
            cbar_kws={'label': 'Count'}
        )
        plt.title('Species Classification Confusion Matrix', fontsize=16, fontweight='bold')
        plt.xlabel('Predicted Species', fontsize=12)
        plt.ylabel('Actual Species', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig('species_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()

    def fine_tune_model(self, epochs=10):

        if self.model is None:
            print("No model found. Please train the model first.")
            return

        print("Starting species model fine-tuning...")

        # Unfreeze the top layers of the base model
        base_model = self.model.layers[0]
        base_model.trainable = True

        # Fine-tune from the top layers
        fine_tune_at = len(base_model.layers) - 20

        # Freeze all the layers before fine_tune_at
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False

        # Use a much lower learning rate for fine-tuning
        self.model.compile(
            optimizer=Adam(learning_rate=0.0001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        # Prepare data
        train_gen, val_gen = self.prepare_data()

        # Continue training with fine-tuning
        fine_tune_history = self.model.fit(
            train_gen,
            epochs=epochs,
            validation_data=val_gen,
            callbacks=[
                EarlyStopping(
                    monitor='val_accuracy',
                    patience=8,
                    restore_best_weights=True,
                    verbose=1
                ),
                ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=4,
                    min_lr=0.00001,
                    verbose=1
                )
            ],
            verbose=1
        )

        # Save fine-tuned model
        fine_tuned_path = self.model_save_path.replace('.h5', '_fine_tuned.h5')
        self.model.save(fine_tuned_path)
        print(f"Fine-tuned species model saved to: {fine_tuned_path}")

        return fine_tune_history

    def predict_species(self, image_path):

        if self.model is None:
            print("No model loaded.")
            return None

        from tensorflow.keras.preprocessing import image

        # Load and preprocess image
        img = image.load_img(image_path, target_size=self.img_size)
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array /= 255.0

        # Make prediction
        predictions = self.model.predict(img_array)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class_idx]

        if self.class_names:
            predicted_species = self.class_names[predicted_class_idx]
            return predicted_species, confidence

        return predicted_class_idx, confidence


def main():

    # Configuration
    data_dir = "dataset/species"
    model_save_path = "models/species_classifier.h5"

    # Create models directory if it doesn't exist
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

    # Initialize trainer
    trainer = SpeciesModelTrainer(
        data_dir=data_dir,
        model_save_path=model_save_path,
        img_size=(224, 224),
        batch_size=16  # Smaller batch size for species training
    )

    try:
        # Train model
        print("=" * 60)
        print("AQUAVISION SPECIES CLASSIFICATION MODEL TRAINING")
        print("=" * 60)

        history = trainer.train_model(epochs=10)

        # Plot training history
        trainer.plot_training_history()

        # Evaluate model
        trainer.evaluate_model()

        # Fine-tune model
        print("\n" + "=" * 60)
        print("STARTING SPECIES MODEL FINE-TUNING")
        print("=" * 60)

        trainer.fine_tune_model(epochs=10)

        # Final evaluation
        trainer.evaluate_model()

        print("\n" + "=" * 60)
        print("SPECIES MODEL TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 60)

    except Exception as e:
        print(f"Species training failed with error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()"""
# train_species_model.py

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models, callbacks
from sklearn.utils.class_weight import compute_class_weight
import json

print("============================================================")
print("AQUAVISION SPECIES CLASSIFICATION MODEL TRAINING")
print("============================================================")

# Paths
train_dir = 'dataset/species_split/train'
val_dir = 'dataset/species_split/val'
test_dir = 'dataset/species_split/test'
model_save_path = 'models/species_classifier.h5'
class_indices_path = 'models/species_indices.npy'

# Hyperparameters
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20
FINE_TUNE_EPOCHS = 10
LEARNING_RATE = 0.001
FINE_TUNE_AT = 100  # Layer to begin fine-tuning from

# Data augmentation and preprocessing
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    zoom_range=0.2
)

train_gen = datagen.flow_from_directory(
    train_dir,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True
)

val_gen = datagen.flow_from_directory(
    val_dir,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

test_gen = datagen.flow_from_directory(
    test_dir,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

class_indices = train_gen.class_indices
num_classes = len(class_indices)
print(f"Found {num_classes} species classes.")

# Save class indices
np.save(class_indices_path, class_indices)
print(f"Class indices saved to: {class_indices_path}")

# Compute class weights for imbalanced dataset
class_weights = compute_class_weight('balanced', classes=np.unique(train_gen.classes),
                                    y=train_gen.classes)
class_weights = dict(enumerate(class_weights))

# Load pretrained model
base_model = MobileNetV2(
    input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
    include_top=False,
    weights='imagenet',
    pooling='avg'
)
base_model.trainable = False  # Freeze for initial training

# Build custom model
x = base_model.output
x = layers.Dense(1024, activation='relu')(x)
output = layers.Dense(num_classes, activation='softmax')(x)

model = models.Model(base_model.input, output)

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Callbacks
early_stop = callbacks.EarlyStopping(patience=5, restore_best_weights=True)
reduce_lr = callbacks.ReduceLROnPlateau(factor=0.2, patience=3)
checkpoint = callbacks.ModelCheckpoint(model_save_path, monitor='val_loss', save_best_only=True)

# Train model
print("Starting species model training...")
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=[early_stop, reduce_lr, checkpoint]
)

# Fine-tuning
print("Starting species model fine-tuning...")
base_model.trainable = True

# Freeze all layers except the top few
for layer in base_model.layers[:FINE_TUNE_AT]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE / 10),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history_fine = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS + FINE_TUNE_EPOCHS,
    initial_epoch=history.epoch[-1],
    callbacks=[early_stop, reduce_lr, checkpoint]
)

# Evaluate on test set
print("Evaluating species model...")
test_results = model.evaluate(test_gen)
print(f"Species Test Accuracy: {test_results[1]:.4f}")
print(f"Species Test Loss: {test_results[0]:.4f}")

# Save final model
model.save(model_save_path)
print(f"Species model saved to: {model_save_path}")

# Save report
report = {
    "class_indices": class_indices,
    "species_count": num_classes,
    "train_samples": train_gen.samples,
    "val_samples": val_gen.samples,
    "test_samples": test_gen.samples,
    "test_accuracy": float(test_results[1]),
    "test_loss": float(test_results[0]),
    "classes": list(class_indices.keys())
}

with open('models/species_training_report.json', 'w') as f:
    json.dump(report, f, indent=4)

print("Species model training completed successfully!")