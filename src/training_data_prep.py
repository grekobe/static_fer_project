import os
import random

import cv2
import numpy as np
import tensorflow as tf

'''img_array = cv2.imread('data/train/angry/Training_3908.jpg')
plt.imshow(img_array)
plt.show()'''

base_dir = os.path.dirname(os.path.abspath(__file__))
train_directory = os.path.join(base_dir, 'data', 'train')
test_directory = os.path.join(base_dir, 'data', 'test')

classes = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

img_size = 224

def preprocess_image(img):
    """Match FER-2013 grayscale training images and MobileNetV2 scaling."""
    if img is None:
        return None

    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    img = cv2.resize(img, (img_size, img_size))
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    img = img.astype(np.float32)
    return tf.keras.applications.mobilenet_v2.preprocess_input(img)

def create_data(directory):
    data = []
    for category in classes:
        path = os.path.join(directory, category)
        class_num = classes.index(category)
        if not os.path.exists(path):
            continue
        for img in os.listdir(path):
            try:
                img_path = os.path.join(path, img)
                img_array = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                processed = preprocess_image(img_array)
                if processed is None:
                    continue
                data.append([processed, class_num])
            except Exception:
                continue
    return data

def get_training_data():
    data = create_data(train_directory)
    random.shuffle(data)

    x = []
    y = []

    for features, label in data:
        x.append(features)
        y.append(label)

    if len(x) == 0:
        return np.array([]), np.array([])

    X = np.array(x, dtype=np.float32).reshape(-1, img_size, img_size, 3)
    Y = np.array(y)
    return X, Y

def get_test_data():
    data = create_data(test_directory)
    
    x = []
    y = []

    for features, label in data:
        x.append(features)
        y.append(label)

    if len(x) == 0:
        return np.array([]), np.array([])

    X = np.array(x, dtype=np.float32).reshape(-1, img_size, img_size, 3)
    Y = np.array(y)
    return X, Y
