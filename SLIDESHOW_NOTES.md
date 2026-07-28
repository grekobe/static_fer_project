# Facial Emotion Recognition Project: Slideshow Notes

## 1. Project Goal

The original goal of this project was to improve standard facial emotion recognition by adding a temporal component.

Most basic facial emotion recognition systems classify each frame independently. The idea behind this project was to use changes across frames, especially facial landmark velocity, to capture motion-based emotional cues. For example, a smile forming over time may be more meaningful than a single still frame.

The intended system was:

- Detect a face from webcam video.
- Track facial landmarks across consecutive frames.
- Calculate how quickly important facial regions were moving.
- Combine that temporal motion information with a CNN-based facial emotion classifier.
- Compare whether temporal information improved emotion recognition compared with a frame-by-frame model.

## 2. Why the Project Changed

The temporal landmark velocity idea turned out to be too large for the time available in a summer semester project.

The difficult parts were not just coding the velocity calculation. The harder issue was building a reliable end-to-end pipeline:

- Stable landmark detection across webcam frames.
- Handling missing or jittery landmarks.
- Normalizing motion for face size, head movement, camera distance, and lighting.
- Designing a model architecture that could combine image features with temporal landmark features.
- Finding or creating labeled video emotion data, since FER-2013 is image-based rather than video-based.
- Training and validating the temporal model fairly against a baseline.

Because of those constraints, the project pivoted to a more realistic goal: build a working FER pipeline, understand its limitations, and improve the parts that were possible within the semester.

## 3. Final Implementation

The final project became a webcam-based facial emotion recognition demo using a CNN transfer-learning approach.

The system includes:

- FER-2013-style image classification with seven emotion classes:
  - angry
  - disgust
  - fear
  - happy
  - neutral
  - sad
  - surprise
- MobileNetV2 as the feature extractor.
- Data augmentation during training.
- Class weighting to reduce the impact of class imbalance.
- Webcam face detection using OpenCV Haar cascades.
- Face cropping and preprocessing before prediction.
- A live demo that smooths predictions over multiple frames.
- Confidence and margin thresholds to avoid overconfident unstable labels.

Even though true landmark velocity was not completed, the final demo still uses a simple temporal smoothing strategy by averaging prediction probabilities over recent frames.

## 4. Key Technical Fixes and Lessons

One major issue was preprocessing mismatch.

The training data was grayscale FER-style face images, but webcam frames are color images from a live camera. If the live demo preprocesses images differently from the training pipeline, the model receives inputs that do not look like the data it learned from.

The project fixed this by using one shared preprocessing function for both evaluation and the live demo:

- Convert image to grayscale.
- Resize to 224 x 224.
- Convert grayscale back to three channels for MobileNetV2.
- Apply MobileNetV2 preprocessing.

This was an important lesson: in machine learning, the demo can fail even if the model trains correctly, simply because training-time and inference-time data are not processed the same way.

## 5. Results

The best evaluated model reached:

- Test accuracy: 46.18%
- Test loss: 1.4056
- Test images evaluated: 7,178

Per-class performance showed that the model worked better for some emotions than others:

- Happy performed best, with an F1 score around 0.67.
- Surprise also performed relatively well, with an F1 score around 0.61.
- Neutral was moderate, with an F1 score around 0.46.
- Angry, sad, fear, and disgust were much weaker.
- Disgust was especially difficult because it had far fewer examples than the other classes.

This explains why the live demo still feels inconsistent. The problem is not only the webcam interface. The trained model itself is limited, especially on visually subtle or underrepresented classes.

## 6. Why the Model Struggled

The model struggled for several reasons:

- FER-2013 is a difficult dataset with low-resolution grayscale facial images.
- Several emotions are visually similar in still frames, such as fear, sad, angry, and neutral.
- Emotion labels can be subjective. Different people may label the same expression differently.
- The dataset is imbalanced, especially for disgust.
- A webcam environment introduces lighting, pose, camera quality, and background differences that are not always represented in the training set.
- A single image often does not contain enough information to recognize emotion confidently.

This supports the original motivation for temporal modeling. Facial emotion is not only about static appearance; it often depends on motion and context.

## 7. What We Learned

This project was valuable because it showed the gap between a promising research idea and a reliable working implementation.

Important lessons included:

- A research idea may be conceptually simple but hard to reproduce without the right dataset, time, and infrastructure.
- Temporal emotion recognition likely requires video-labeled data, not just image-labeled data.
- Preprocessing consistency is critical for machine learning systems.
- Evaluation metrics matter more than how the live demo feels subjectively.
- Class imbalance can seriously affect model behavior.
- Some emotion classes are much harder than others.
- A working baseline is necessary before adding more complex features.
- Building the demo revealed practical issues that are hidden in a training notebook, such as unstable predictions, face detection errors, and domain shift from dataset images to webcam frames.

## 8. Why the Project Was Still Valuable

Even though the original temporal landmark velocity result was not reproduced, the project still produced meaningful outcomes.

The project created a complete baseline FER system from training to evaluation to live webcam inference. That baseline is necessary before any temporal method can be tested.

It also helped identify why the original idea is valuable. The weaknesses of the still-image model show that emotion recognition often needs more than one frame. The model had trouble with subtle expressions, ambiguous classes, and live webcam conditions. These are exactly the kinds of problems temporal information might help address.

The project also clarified what would be needed for future work:

- A labeled video emotion dataset.
- Reliable facial landmark tracking.
- A way to normalize landmark motion across different face sizes and head poses.
- A model that combines visual frame features with temporal motion features.
- A stronger baseline model for fair comparison.

So the project did not fail; it narrowed the problem. It showed that standard FER is challenging, built a working baseline, exposed the limits of frame-by-frame classification, and created a clearer roadmap for a future temporal approach.

## 9. Suggested Slide Structure

1. Title slide
   Facial Emotion Recognition with an Attempted Temporal Extension

2. Motivation
   Emotion is dynamic, so motion across frames may help more than single-frame classification.

3. Original Plan
   Use facial landmark velocity to improve standard FER.

4. Challenge
   Temporal landmark modeling required reliable tracking, video labels, normalization, and more time than available.

5. Pivot
   Build and improve a strong baseline FER pipeline first.

6. Final System
   MobileNetV2, FER-style preprocessing, OpenCV webcam face detection, live prediction smoothing.

7. Results
   46.18% test accuracy, with strong class differences.

8. Error Analysis
   Happy and surprise worked best; disgust, fear, sad, and angry were weak.

9. Lessons Learned
   Preprocessing consistency, class imbalance, domain shift, and evaluation are critical.

10. Value of the Project
    The project produced a working baseline and showed why temporal FER remains a meaningful future direction.

11. Future Work
    Add video-labeled data, landmark tracking, normalized velocity features, and a temporal model.

## 10. Closing Point

The most important takeaway is that the project became an honest engineering investigation.

The original idea was ambitious. The final result did not prove that landmark velocity improves FER, but it did show why standard FER is hard, what a baseline system needs, and what technical pieces must exist before a temporal improvement can be tested responsibly.
