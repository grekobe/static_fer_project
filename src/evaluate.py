import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import cv2
import numpy as np
from tensorflow import keras
import training_data_prep as tdp
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATHS = [
    os.path.join(BASE_DIR, "models", "best_model.keras"),
    os.path.join(BASE_DIR, "models", "final_model.keras"),
    os.path.join(BASE_DIR, "models", "third_model.keras"),
    os.path.join(BASE_DIR, "models", "second_model.h5"),
    os.path.join(BASE_DIR, "models", "first_model.h5"),
]
BATCH_SIZE = 128


def iter_test_batches(batch_size=BATCH_SIZE):
    batch_images = []
    batch_labels = []

    for class_num, category in enumerate(tdp.classes):
        class_dir = os.path.join(tdp.test_directory, category)
        if not os.path.isdir(class_dir):
            continue

        for filename in sorted(os.listdir(class_dir)):
            img_path = os.path.join(class_dir, filename)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            processed = tdp.preprocess_image(img)
            if processed is None:
                continue

            batch_images.append(processed)
            batch_labels.append(class_num)

            if len(batch_images) == batch_size:
                yield np.array(batch_images, dtype=np.float32), np.array(batch_labels)
                batch_images = []
                batch_labels = []

    if batch_images:
        yield np.array(batch_images, dtype=np.float32), np.array(batch_labels)

def evaluate():
    model_path = None
    for path in MODEL_PATHS:
        if os.path.exists(path):
            model_path = path
            break
    
    if not model_path:
        print("No model found. Please train the model first.")
        return

    print(f"Loading model from {model_path}...", flush=True)
    model = keras.models.load_model(model_path)

    print("Evaluating model...", flush=True)
    y_true = []
    y_pred = []
    total_loss = 0.0
    total_correct = 0
    total_seen = 0

    for X_batch, Y_batch in iter_test_batches():
        predictions = model.predict_on_batch(X_batch)
        batch_pred = np.argmax(predictions, axis=1)

        batch_size = len(Y_batch)
        clipped = np.clip(predictions[np.arange(batch_size), Y_batch], 1e-7, 1.0)
        total_loss += float(np.sum(-np.log(clipped)))
        total_correct += int(np.sum(batch_pred == Y_batch))
        total_seen += batch_size
        y_true.extend(Y_batch.tolist())
        y_pred.extend(batch_pred.tolist())

    if total_seen == 0:
        print("No test data found. Please ensure src/data/test exists and contains images.")
        return

    loss = total_loss / total_seen
    accuracy = total_correct / total_seen
    print(f"Loaded and evaluated {total_seen} test images.", flush=True)
    print(f"\nTest Accuracy: {accuracy*100:.2f}%", flush=True)
    print(f"Test Loss: {loss:.4f}", flush=True)

    classes = tdp.classes
    print("\nClassification Report:", flush=True)
    print(classification_report(y_true, y_pred, target_names=classes, zero_division=0), flush=True)

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    fig.colorbar(image, ax=ax)
    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.set_yticklabels(classes)

    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax.text(col, row, cm[row, col], ha='center', va='center', color='black')

    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    
    save_path = os.path.join(BASE_DIR, 'test_results_confusion_matrix.png')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)
    print(f"\nConfusion matrix saved to {save_path}", flush=True)

if __name__ == "__main__":
    evaluate()
