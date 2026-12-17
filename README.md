# 🧠 BASICS OF DEEP LEARNING ALGORITHMS

## 📌 Deep Learning Projects

This repository contains four independent deep-learning programs demonstrating computer vision and natural-language processing techniques. The projects use TensorFlow/Keras and PyTorch.

## 📂 Projects Included

| Project | Area | Main Approach | Dataset / Input |
|---|---|---|---|
| Facial Emotion Detection | Computer Vision | CNN with OpenCV webcam face detection | Five emotion image folders; live webcam frames |
| Image Classification using PyTorch | Computer Vision | ResNet18 Transfer Learning | CIFAR-10 |
| IMDB Sentiment Analysis using LSTM | Natural Language Processing | Embedding and stacked LSTM | Keras IMDB movie-review dataset |
| IMDB Sentiment Analysis using RNN | Natural Language Processing | Embedding and stacked SimpleRNN | Keras IMDB movie-review dataset |

---

## 1. 😊 Facial Emotion Detection

### Overview

This project trains a Convolutional Neural Network (CNN) to classify facial images into five emotion categories:

- Angry
- Happy
- Neutral
- Sad
- Surprise

The training script reads grayscale face images, resizes them to 48 × 48, rescales pixel values, and trains a CNN with convolution, max-pooling, flattening, and dense layers.

The trained model architecture and weights are saved separately.

The webcam script uses OpenCV's Haar cascade face detector to locate faces in live video. Each detected face is converted to grayscale, resized to 48 × 48, normalized, and passed to the trained model. The predicted emotion is displayed on the video frame.

### Files

- `face_train.py` — Trains the CNN and saves the model architecture and weights.
- `cam.py` — Loads the saved model and performs webcam-based emotion prediction.
- `modelGG.json` — Saved Keras model architecture.
- `model1GG.weights.h5` — Saved model weights.

### Dataset Layout

The training script expects five class folders under one dataset directory.

```text
dataset/
├── Angry/
├── Happy/
├── Neutral/
├── Sad/
└── Surprise/
```

Update the paths in `face_train.py` to match your computer and make sure the folder names match the class names used by the generator.

### Model Configuration

- Image size: 48 × 48
- Color mode: Grayscale
- Batch size: 16
- Training epochs: 5

### How to Run

```bash
python face_train.py
python cam.py
```

Before running `cam.py`, ensure that `modelGG.json` and `model1GG.weights.h5` are in the locations specified in that script, or update those paths.

A working webcam is required. Press `q` in the webcam window to quit.

---

## 2. 🖼️ Image Classification using PyTorch

### Overview

This program classifies images into the ten CIFAR-10 categories using a pretrained ResNet18 model.

### Working Process

1. Selects a CUDA GPU when available, otherwise uses the CPU.
2. Resizes images and applies ImageNet normalization.
3. Downloads the CIFAR-10 training and test datasets through torchvision.
4. Starts with a pretrained ResNet18 and replaces its final layer with a ten-class output layer.
5. Trains the new final layer, then fine-tunes the full network with a smaller learning rate.
6. Evaluates the model on test data and predicts a sample image.
7. Saves the model parameters to `resnet18_cifar10.pth`.

The current script uses a subset of 5,000 training images and 1,000 test images to keep the demonstration relatively quick.

### File

- `ImageDetectionPytorch.py`

### How to Run

```bash
python ImageDetectionPytorch.py
```

The CIFAR-10 dataset is downloaded automatically on the first run and stored in the `data/` directory. The trained weights are saved as `resnet18_cifar10.pth`.

---

## 3. 💬 IMDB Sentiment Analysis using LSTM

### Overview

This project predicts whether an IMDB movie review is positive or negative using a Long Short-Term Memory (LSTM) neural network.

### Working Process

1. Loads the IMDB dataset provided by Keras, limited to a vocabulary of 10,000 words.
2. Pads or truncates reviews to a fixed length of 200 tokens.
3. Converts token IDs into learned word embeddings.
4. Uses two stacked LSTM layers, dropout, and dense layers to learn review patterns.
5. Trains for four epochs and evaluates on the test set.
6. Encodes a sample review and predicts its sentiment.

The final sigmoid output represents the model's estimated probability for the positive class. A threshold of 0.5 is used to choose the displayed label.

### File

- `LSTM_imdb.py`

### How to Run

```bash
python LSTM_imdb.py
```

Keras downloads the IMDB dataset automatically when it is first needed.

---

## 4. 📝 IMDB Sentiment Analysis using RNN

### Overview

This project performs the same positive/negative IMDB review classification task using stacked SimpleRNN layers instead of LSTM layers.

### Working Process

1. Loads the Keras IMDB dataset with a vocabulary limit of 10,000 words.
2. Pads reviews to 200 tokens.
3. Creates word embeddings.
4. Applies dropout and two stacked SimpleRNN layers.
5. Adds dense layers and a sigmoid output.
6. Trains for five epochs, evaluates test accuracy, and predicts the sentiment of a test review.

### File

- `rnn_imdb.py`

### How to Run

```bash
python rnn_imdb.py
```

Keras downloads the IMDB dataset automatically when it is first needed.

---

## ⚙️ Requirements

Use Python 3.9 or a compatible Python version supported by the TensorFlow and PyTorch releases installed on your system.

### Install Required Packages

```bash
python -m pip install tensorflow opencv-python numpy torch torchvision
```

If you use a virtual environment, activate it before installing the packages and running the scripts.

---

## 📁 Repository Structure

```text
Deep-Learning-Projects/
│
├── cam.py
├── face_train.py
├── modelGG.json
├── model1GG.weights.h5
├── ImageDetectionPytorch.py
├── LSTM_imdb.py
├── rnn_imdb.py
└── README.md
```

Generated items such as `data/` and `resnet18_cifar10.pth` may appear after running the relevant scripts.

---

## ⚠️ Notes Before Running

- The facial emotion scripts contain machine-specific Windows dataset/model paths. Change them to valid paths on your computer before running.
- Keep `modelGG.json` and `model1GG.weights.h5` together, or update the paths in `cam.py`.
- The facial emotion training script expects the five emotion folders to be organized under the dataset root.
- The webcam prediction program requires camera access.
- The CIFAR-10 and IMDB datasets are downloaded by their respective Keras or torchvision dataset loaders. An internet connection may be needed for the first run.
- Training time and accuracy depend on the computer, installed libraries, dataset, and runtime environment. No accuracy result is guaranteed by this README.

---

## 🎯 Learning Outcomes

These examples provide practice with:

- CNN-based image classification.
- Face detection with OpenCV.
- Transfer learning and fine-tuning with ResNet18.
- Text preprocessing and sequence padding.
- Embedding layers, RNNs, and LSTMs.
- Model training, evaluation, prediction, and saving.

---

## 🏁 Conclusion

This collection demonstrates how deep-learning techniques can be applied to two broad areas: computer vision and natural-language processing. It includes facial emotion recognition, general image classification, and movie-review sentiment analysis using recurrent neural networks.

The projects provide practical experience with popular deep-learning frameworks and demonstrate how neural networks can be trained and applied to real-world classification tasks.
