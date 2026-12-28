# HaGRIDv2: 33 gesture + neutral recognition

This separate experimental recognizer supports all 33 HaGRIDv2 gesture
labels and no_gesture. It does not modify the previous seven-class MLP,
simulator, safety supervisor, or physical robot commands.

## Run the webcam preview

From the repository root, activate the environment that already runs
MediaPipe/OpenCV for the webcam. Extract the trusted model package:

```bash
mkdir -p dataset_experiments/hagrid33_model
unzip ~/Downloads/G1_HaGRID_33_Gesture_Model.zip -d dataset_experiments/hagrid33_model
python3 hagrid33.py
```

Press q to quit. One gesture per frame is displayed; both hands may be
needed for a two-hand class. Stand alone in the frame, show the whole hand(s)
and face/upper body when practical. The preview sends no commands. The
current version consumes only hand landmarks, not face/body landmarks.

The 34-class model uses a numeric NPZ of the MLP weights (no pickle at
inference), with NumPy and the project's existing MediaPipe/OpenCV.
For optional still-image recognition use `python3 hagrid33.py --image path.jpg`.
The default threshold is 0.70; below that, or when no usable hand is detected,
the result is no_gesture/uncertain. Confidence is not calibrated.

## Classes

Single-hand: call, dislike, fist, four, like, mute, grabbing, grip, ok, one,
palm, peace, peace_inverted, rock, point, little_finger, stop, stop_inverted,
three, three2, two_up, two_up_inverted, middle_finger, three3, three_gun,
thumb_index.

Two-hand: thumb_index2, holy, timeout, take_picture, xsign, hand_heart,
hand_heart2. Neutral: no_gesture.

Here stop is the original HaGRID flat-hand class, not the old project's
spread-palm STOP label and not a control command. one is the raised index;
point is the HaGRID pointing class. Motion, context and robot action mapping
are separate projects.

## Training source and architecture

Official [HaGRIDv2](https://github.com/hukenovs/hagrid) annotation archive,
including published MediaPipe 2D landmarks (not full-resolution images).
Retained original train/validation/test splits and checked sampled subject
and image IDs for overlap. Sampled 34,000 training, 6,788 validation and
10,200 test frames with usable matched landmarks. Mirroring and dropping
incidental neutral hands in training produced 78,202 vectors.
Input: 176 normalized one/two-hand shape, position and joint-geometry
features. Hidden layers: 192, 128, 64 ReLU; 34 outputs. Class-balanced
sample weights, Adam, seed 42, 100 iterations (iteration limit reached).
There is no depth input because official annotations provide x/y only.

To reproduce (requires about 720 MB download, not the 1.5 TB image corpus):

```bash
mkdir -p dataset_experiments
curl -fL --retry 2 -o dataset_experiments/hagridv2-annotations.zip \
  https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/annotations_with_landmarks/annotations.zip
python3 train_hagrid33.py extract --archive dataset_experiments/hagridv2-annotations.zip
python3 train_hagrid33.py train --output-dir dataset_experiments/hagrid33_retrained
python3 -m unittest test_hagrid33
```

Training uses the repository's pinned scikit-learn 1.7.2. The model trainer
exports numeric NPZ inference weights and a trusted joblib training artifact.
The original annotations and derived features are kept out of Git.

## Results

- 10,200 held-out official annotation frames: 98.52% raw classification,
  98.27% after confidence rejection. All 34 classes had at least 92% recall
  on this filtered landmark test.
- Separate real-image pipeline experiment: 510 validation images (15 per
  class, matched to official validation annotation IDs), 84.90% accuracy
  after confidence rejection using MediaPipe 0.10.21, 85.10% raw. Every
  gesture class had correct predictions, but some were substantially weaker.
  Holy: 6/15, dislike: 9/15, timeout and xsign: 10/15 each.
  No hands were detected in 35 images; 23 two-hand gesture frames lacked
  two detected hands. This shows the importance of end-to-end testing.

Image source: [HaGRIDv2 512px 10GB subset](https://huggingface.co/datasets/testdummyvt/hagRIDv2_512px_10GB).
Evaluation scripts and JSON metrics document the difference between
landmark-only and image-to-prediction accuracy. Neither is a live G1 camera
or webcam test. No accuracy is claimed for the user's environment.
The original licensing terms apply; see upstream license and attribution.

Next steps: gather live webcam recordings, strengthen low recall classes
and hand detection, and verify neutral rejection before any simulator
integration. No motion or stop commands are enabled here.
