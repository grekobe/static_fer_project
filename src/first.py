'''import tensorflow as tf
import cv2
import os
import matplotlib.pyplot as plt
import numpy as np
import random

img_array = cv2.imread('data/train/angry/Training_3908.jpg')
plt.imshow(img_array)
plt.show()

train_directory = 'data/train/'
classes = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

for category in classes:
    path = os.path.join(train_directory, category)
    for img in os.listdir(path):
        img_array = cv2.imread(os.path.join(path, img))
        # back_to_rgb = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
        plt.imshow(cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB))
        plt.show()
        break
    break

img_size = 224

new_array = cv2.resize(img_array, (img_size, img_size))
plt.imshow(cv2.cvtColor(new_array, cv2.COLOR_BGR2RGB))
plt.show()

training_data = []

def create_training_data():
    for category in classes:
        path = os.path.join(train_directory, category)
        class_num = classes.index(category)
        for img in os.listdir(path):
            try:
                img_array = cv2.imread(os.path.join(path, img))
                new_array = cv2.resize(img_array, (img_size, img_size))
                training_data.append([new_array, class_num])
            except Exception as e:
                pass


create_training_data()
print(len(training_data))

temp = np.array(training_data)
print(temp.shape)

random.shuffle(training_data)

x = [] ## data / feature
y = [] ## label

for features, label in training_data:
    x.append(features)
    y.append(label)

X = np.array(x).reshape(-1, img_size, img_size, 3) ## converting to 4 dimensions
print(X.shape)

# Normalizing the data
X = X / 255.0'''