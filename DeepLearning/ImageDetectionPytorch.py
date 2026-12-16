# -*- coding: utf-8 -*-
"""
Created on Wed Dec  9 15:39:44 2026

@author: Poojitha
"""

############image detection pytorch
"""
Transfer Learning with PyTorch (No custom functions/classes)
Task: Image classification into 10 categories
Dataset: CIFAR-10 (built into torchvision, auto-downloads on first run)
Pretrained model: ResNet18 (trained on ImageNet)
Install (if needed):  pip install torch torchvision
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models

# -----------------------------------------------------
# STEP 1: Choose device (GPU if available, else CPU)
# -----------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -----------------------------------------------------
# STEP 2: Prepare the image transforms
# -----------------------------------------------------
# ResNet18 was trained on ImageNet, so images must be resized and
# normalized with the same mean/std values ImageNet used.
transform = transforms.Compose([
    transforms.Resize(128),                  # CIFAR images are 32x32; enlarge them
    transforms.ToTensor(),                   # PIL image -> tensor with values 0-1
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# -----------------------------------------------------
# STEP 3: Load the built-in dataset
# -----------------------------------------------------
train_data = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
test_data = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)

class_names = train_data.classes
print("Classes:", class_names)

# Use a small subset so training is quick (remove these 2 lines to use all data)
train_data = Subset(train_data, range(5000))
test_data = Subset(test_data, range(1000))

# DataLoaders feed the data to the model in batches
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

# -----------------------------------------------------
# STEP 4: Load the pretrained model
# -----------------------------------------------------
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# Freeze all pretrained layers so their weights are NOT updated at first
for param in model.parameters():
    param.requires_grad = False

# -----------------------------------------------------
# STEP 5: Replace the final layer with one for our 10 classes
# -----------------------------------------------------
# ResNet18's original last layer (fc) outputs 1000 ImageNet classes.
# We swap it for a new layer with 10 outputs. New layers are trainable
# by default, so only this layer learns in phase 1.
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 10)

model = model.to(device)

# -----------------------------------------------------
# STEP 6: Loss function and optimizer
# -----------------------------------------------------
loss_function = nn.CrossEntropyLoss()

# Only pass the trainable parameters (the new fc layer) to the optimizer
optimizer = optim.Adam(model.fc.parameters(), lr=0.001)

# -----------------------------------------------------
# STEP 7: PHASE 1 - Train only the new final layer
# -----------------------------------------------------
num_epochs = 3

for epoch in range(num_epochs):
    model.train()                       # training mode
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()           # clear old gradients
        outputs = model(images)         # forward pass
        loss = loss_function(outputs, labels)
        loss.backward()                 # backpropagation: compute gradients
        optimizer.step()                # optimizer updates the weights

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    print("Phase 1 - Epoch", epoch + 1, "| Loss:", round(running_loss / len(train_loader), 4),
          "| Train Accuracy:", round(100 * correct / total, 2), "%")

# -----------------------------------------------------
# STEP 8: PHASE 2 - Fine-tune the whole model with a tiny learning rate
# -----------------------------------------------------
for param in model.parameters():
    param.requires_grad = True          # unfreeze everything

optimizer = optim.Adam(model.parameters(), lr=0.00001)   # much smaller lr

fine_tune_epochs = 2

for epoch in range(fine_tune_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_function(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    print("Phase 2 - Epoch", epoch + 1, "| Loss:", round(running_loss / len(train_loader), 4),
          "| Train Accuracy:", round(100 * correct / total, 2), "%")

# -----------------------------------------------------
# STEP 9: Evaluate on the test set
# -----------------------------------------------------
model.eval()                            # evaluation mode (turns off dropout etc.)
correct = 0
total = 0

with torch.no_grad():                   # no gradients needed for testing
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print("Test Accuracy:", round(100 * correct / total, 2), "%")

# -----------------------------------------------------
# STEP 10: Predict on a single new image
# -----------------------------------------------------
image, true_label = test_data[0]        # one image from the test set
image_batch = image.unsqueeze(0).to(device)   # add batch dimension: (1, 3, 128, 128)

with torch.no_grad():
    output = model(image_batch)
    probabilities = torch.softmax(output, dim=1)
    confidence, predicted_index = torch.max(probabilities, 1)

print("Predicted class:", class_names[predicted_index.item()])
print("Confidence: {:.2f}%".format(confidence.item() * 100))
print("Actual class:   ", class_names[true_label])

# Save the trained model
torch.save(model.state_dict(), "resnet18_cifar10.pth")
print("Model saved as resnet18_cifar10.pth")
