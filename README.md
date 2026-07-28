# Facial Emotion Recognition with Temporal Smoothing

This project implements a real-time facial emotion recognition system using a deep learning approach based on **MobileNetV2**. It classifies facial expressions into seven categories: Angry, Disgust, Fear, Happy, Neutral, Sad, and Surprise.

## Project Overview

The system uses a transfer learning approach where a pre-trained MobileNetV2 model (trained on ImageNet) is used as a feature extractor, with custom dense layers added on top for specific emotion classification. 

### Core Components:
- `src/train.py`: The training pipeline including data augmentation, transfer learning, and robust callbacks.
- `src/live_demo.py`: Real-time webcam inference with temporal smoothing and sudden change detection.
- `src/training_data_prep.py`: Preprocessing utility for the FER-2013 dataset.

---

## Recent Improvements & Evolution

The project has undergone significant architectural and performance improvements to transition from a basic image classifier to a robust real-time system.

### 1. Robust Training Pipeline
- **Transfer Learning (Frozen Base):** Unlike the previous version which likely trained a model from scratch (resulting in extremely long training times and high risk of overfitting), we now use a frozen MobileNetV2 base. This focuses training on the top layers, making it significantly faster and more stable.
- **Advanced Callbacks:** 
    - `EarlyStopping`: Automatically terminates training when the model stops improving, preventing wasted computation.
    - `ModelCheckpoint`: Continuously saves the **best** version of the model (`best_model.keras`) based on validation accuracy, ensuring you don't lose progress if training is interrupted.
    - `ReduceLROnPlateau`: Dynamically adjusts the learning rate to help the model converge more effectively.
- **Data Augmentation & Regularization:** Added on-GPU random flips, rotations, and zooms, along with Dropout layers to prevent the model from simply memorizing the training data.

### 2. Temporal Velocity & Smoothing (Live Demo)
The biggest change in the live recognition is the transition from **Static Prediction** to **Temporal Awareness**:
- **Sliding Window (10-frame):** Instead of flickering between labels based on a single frame's noise, the system now maintains a sliding window of probability distributions.
- **Probability Averaging:** Predictions are smoothed over time, leading to much more stable UI bars and label transitions.
- **Velocity Tracking:** The system calculates the "velocity" of emotion changes. If a confidence surge is detected (e.g., a sudden transition from Neutral to Surprise), it displays a "Sudden Change!" warning.

### 3. Performance Optimizations
- **Smart Loading:** The model and face classifiers are loaded once at startup. Previously, reloading the model inside the loop caused significant lag.
- **Preprocessing Alignment:** Both training and inference now use `tf.keras.applications.mobilenet_v2.preprocess_input`, ensuring the data matches the range (-1 to 1) expected by the pre-trained weights.

---

## Why this is better

1. **Stability:** The live demo is no longer "jittery." Even if a single frame is blurry or poorly lit, the temporal window maintains a consistent prediction.
2. **Speed:** Training that previously took 24 hours can now reach a usable state in a fraction of the time due to transfer learning and early stopping.
3. **Reliability:** By handling class imbalance with weights and using a validation-split strategy, the accuracy reported during training (e.g., ~45% for FER-2013) is a real-world indicator of performance, unlike higher numbers that might come from overfitting.
4. **Resilience:** You can stop training at any time, and `best_model.keras` will always contain the highest-performing weights discovered so far.

---

## Setup & Usage

### 1. Requirements
Install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Training
Ensure your data is in `src/data/train` and `src/data/test` and run:
```bash
python src/train.py
```

To resume training from the last best checkpoint:
```bash
python src/train.py --resume
```
This is useful if your training was interrupted.

To **Fine-Tune** the model (unfreeze the base model layers for better accuracy):
```bash
python src/train.py --resume --fine-tune
```
Fine-tuning unfreezes the top 20 layers of the MobileNetV2 base and uses a very small learning rate (1e-5) to adapt the vision to specific facial features. This is the best way to push past the ~45% accuracy plateau.

### 3. Evaluation
To test the model on the dedicated test dataset:
```bash
python src/evaluate.py
```
This will display accuracy, a detailed classification report, and save a confusion matrix as `test_results_confusion_matrix.png`.

### 4. Live Demo
Run the real-time demo using your webcam:
```bash
python src/live_demo.py
```
*The demo will automatically attempt to load `models/best_model.keras` or `models/final_model.h5`.*

---

## References & Citations

This project builds upon several foundational works in the field of Computer Vision and Deep Learning:

1.  **MobileNetV2:** Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L. C. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 4510-4520.
2.  **FER-2013 Dataset:** Goodfellow, I. J., Erhan, D., Carrier, P. L., Courville, A., Mirza, M., Hamner, B., ... & Bengio, Y. (2013). Challenges in Representation Learning: A report on three machine learning contests. *International Conference on Neural Information Processing*, 117-124.
3.  **Keras & TensorFlow:** Chollet, F., & others. (2015). Keras. [GitHub](https://github.com/fchollet/keras). Abadi, M., et al. (2015). TensorFlow: Large-scale machine learning on heterogeneous systems. [Software available from tensorflow.org](https://www.tensorflow.org/).
4.  **OpenCV:** Bradski, G. (2000). The OpenCV Library. *Dr. Dobb's Journal of Software Tools*.
5.  **Haar Cascades for Face Detection:** Viola, P., & Jones, M. (2001). Rapid Object Detection using a Boosted Cascade of Simple Features. *Proceedings of the 2001 IEEE Computer Society Conference on Computer Vision and Pattern Recognition (CVPR)*.
