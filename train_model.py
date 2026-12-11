# train_final_disease_model.py
"""
AQUAVISION - Final Fish Disease Classifier (3 Classes)
Classes: Bacterial, Fungal, Healthy
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# ===========================
# Configuration
# ===========================
DATA_DIR = 'dataset/disease_3class'
MODEL_SAVE_PATH = 'models/final_disease_model.keras'
REPORT_PATH = 'models/final_training_report.json'

# Hyperparameters
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 1e-4
PATIENCE = 10

# Create models directory
os.makedirs('models', exist_ok=True)

# ===========================
# Data Generators (No augmentation for val/test)
# ===========================
print("📊 Loading datasets...")

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.15,
    height_shift_range=0.15,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.7, 1.3],
    fill_mode='nearest'
)

val_test_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    os.path.join(DATA_DIR, 'train'),
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True
)

val_gen = val_test_datagen.flow_from_directory(
    os.path.join(DATA_DIR, 'val'),
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

test_gen = val_test_datagen.flow_from_directory(
    os.path.join(DATA_DIR, 'test'),
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

class_names = list(train_gen.class_indices.keys())
print(f"✅ Classes: {class_names}")
print(f"   Train: {train_gen.samples} | Val: {val_gen.samples} | Test: {test_gen.samples}")

# ===========================
# Focal Loss (for robust minority-class learning)
# ===========================
def focal_loss(gamma=2.0, alpha=0.8):
    def loss(y_true, y_pred):
        epsilon = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)
        ce = -y_true * tf.math.log(y_pred)
        weight = alpha * y_true * tf.pow((1 - y_pred), gamma)
        fl = weight * ce
        return tf.reduce_mean(tf.reduce_sum(fl, axis=1))
    return loss

# ===========================
# Build Model: MobileNetV2
# ===========================
print("🔧 Building MobileNetV2 model...")
base_model = MobileNetV2(
    input_shape=(*IMAGE_SIZE, 3),
    include_top=False,
    weights='imagenet'
)

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)  # Prevent overfitting
predictions = Dense(len(class_names), activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss=focal_loss(gamma=2.0, alpha=0.8),
    metrics=['accuracy']
)

print("✅ Model built.")

# ===========================
# Callbacks
# ===========================
callbacks = [
    EarlyStopping(patience=PATIENCE, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-7, verbose=1),
    ModelCheckpoint(MODEL_SAVE_PATH, monitor='val_accuracy', save_best_only=True, verbose=1)
]

# ===========================
# Train
# ===========================
print("🚀 Starting training...")
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# ===========================
# Evaluate
# ===========================
print("🧪 Evaluating on test set...")
test_loss, test_acc = model.evaluate(test_gen, verbose=0)
print(f"🎉 Final Test Accuracy: {test_acc:.4f}")

# ===========================
# Save Report
# ===========================
report = {
    "model": "MobileNetV2",
    "task": "fish_disease_classification_3class",
    "classes": class_names,
    "class_indices": train_gen.class_indices,
    "train_samples": train_gen.samples,
    "val_samples": val_gen.samples,
    "test_samples": test_gen.samples,
    "final_test_accuracy": float(test_acc),
    "final_test_loss": float(test_loss),
    "epochs_trained": len(history.history['loss']),
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "loss_function": "focal_loss(gamma=2.0, alpha=0.8)",
    "augmentation": "rotation=15, zoom=0.2, brightness=[0.7,1.3]"
}

with open(REPORT_PATH, 'w') as f:
    json.dump(report, f, indent=4)

print(f"✅ Model saved to: {MODEL_SAVE_PATH}")
print(f"✅ Report saved to: {REPORT_PATH}")
print("🎉 Final disease model training completed!")