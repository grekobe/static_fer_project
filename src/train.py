

import argparse
import os
import sys
import ssl

import numpy as np
from sklearn.utils import class_weight
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import training_data_prep as tdp

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.keras")
FINAL_MODEL_PATH = os.path.join(MODELS_DIR, "final_model.keras")
RESUME_MODEL_PATHS = [
    BEST_MODEL_PATH,
    FINAL_MODEL_PATH,
    os.path.join(MODELS_DIR, "third_model.keras"),
    os.path.join(MODELS_DIR, "second_model.h5"),
    os.path.join(MODELS_DIR, "first_model.h5"),
]

def train():
    parser = argparse.ArgumentParser(description="Train the Facial Emotion Recognition model.")
    parser.add_argument("--resume", action="store_true", help="Resume training from the best saved model if it exists.")
    parser.add_argument("--fine-tune", action="store_true", help="Unfreeze the top of the base model for fine-tuning.")
    parser.add_argument("--epochs", type=int, default=50, help="Maximum number of epochs to train.")
    args = parser.parse_args()

    # Fix SSL certificate verification issue on macOS
    if sys.platform == "darwin":
        ssl._create_default_https_context = ssl._create_unverified_context

    X, Y = tdp.get_training_data()
    
    if len(X) == 0:
        print("No training data found. Please ensure src/data/train exists and contains images.")
        return
    
    # Split data into training and validation sets
    X_train, X_val, Y_train, Y_val = train_test_split(X, Y, test_size=0.2, random_state=42, stratify=Y)

    # Calculate class weights to handle imbalance
    weights = class_weight.compute_class_weight('balanced', classes=np.unique(Y_train), y=Y_train)
    class_weights = dict(zip(np.unique(Y_train), weights))

    print(f"Training images: {len(X_train)} | validation images: {len(X_val)}")
    print("Class weights:", {tdp.classes[index]: round(weight, 3) for index, weight in class_weights.items()})
    
    model = None
    loaded_from_checkpoint = False
    if args.resume:
        for model_path in RESUME_MODEL_PATHS:
            if os.path.exists(model_path):
                print(f"Resuming training from {model_path}...")
                model = keras.models.load_model(model_path)
                loaded_from_checkpoint = True
                break
        if model is None:
            print("No saved model found. Starting from scratch.")

    if model is None:
        print("Building new model...")
        # Data Augmentation layers
        data_augmentation = keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
        ], name="augmentation")

        base_model = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
        base_model.trainable = False  # Initial training with frozen base

        inputs = keras.Input(shape=(224, 224, 3))
        x = data_augmentation(inputs)
        x = base_model(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.2)(x)  # Regularization
        
        x = layers.Dense(128)(x)
        x = layers.Activation("relu")(x)
        x = layers.Dropout(0.2)(x)
        
        x = layers.Dense(64)(x)
        x = layers.Activation("relu")(x)
        
        outputs = layers.Dense(7, activation="softmax")(x)

        model = keras.Model(inputs, outputs)
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    
    # Handle Fine-Tuning flag
    if args.fine_tune and not loaded_from_checkpoint:
        print("Skipping fine-tuning because no trained checkpoint was loaded.")
        print("Run once without --fine-tune first, then rerun with --resume --fine-tune.")

    if args.fine_tune and loaded_from_checkpoint:
        print("Preparing for fine-tuning...")
        # Find the MobileNetV2 base model in the functional API
        base_model = None
        for layer in model.layers:
            if isinstance(layer, keras.Model) or layer.name.startswith('mobilenetv2'):
                base_model = layer
                break
        
        if base_model:
            print("Unfreezing the top 20 layers of the base model...")
            base_model.trainable = True
            # We unfreeze only the top layers, keep bottom layers frozen
            for layer in base_model.layers[:-20]:
                layer.trainable = False
            
            # Recompile with a very small learning rate
            model.compile(
                optimizer=keras.optimizers.Adam(1e-5),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"]
            )
        else:
            print("Warning: Could not find base model to unfreeze. Proceeding with current state.")
    
    # Ensure the models directory exists
    os.makedirs(MODELS_DIR, exist_ok=True)

    # Callbacks for better training control
    callbacks = [
        keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor='val_accuracy'),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, monitor='val_loss'),
        keras.callbacks.ModelCheckpoint(BEST_MODEL_PATH, save_best_only=True, monitor='val_accuracy')
    ]

    model.fit(
        X_train, Y_train, 
        epochs=args.epochs, 
        validation_data=(X_val, Y_val),
        class_weight=class_weights,
        callbacks=callbacks
    )
    
    model.save(FINAL_MODEL_PATH)
    model.summary()

    """
    NOTE: TO IMPLEMENT TRUE TEMPORAL VELOCITY (CNN-LSTM):
    To capture motion better, you can wrap the model in TimeDistributed layers.
    This requires changing the input shape to (None, 224, 224, 3) where None is the sequence length.
    
    Example:
    sequence_input = layers.Input(shape=(10, 224, 224, 3)) # 10 frame sequences
    x = layers.TimeDistributed(data_augmentation)(sequence_input)
    x = layers.TimeDistributed(base_model)(x)
    x = layers.TimeDistributed(layers.GlobalAveragePooling2D())(x)
    x = layers.LSTM(64)(x) # This learns the 'velocity' of features
    outputs = layers.Dense(7, activation="softmax")(x)
    temporal_model = keras.Model(sequence_input, outputs)
    """




if __name__ == "__main__":
    train()
