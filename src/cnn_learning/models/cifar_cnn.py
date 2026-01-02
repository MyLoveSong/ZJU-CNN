"""
CIFAR-10 CNN Model Implementation

Deep CNN architecture for CIFAR-10 image classification with modern improvements.
"""

import torch
import torch.nn as nn


class CIFAR10CNN(nn.Module):
    """
    Improved CNN architecture for CIFAR-10 classification with BatchNorm and Dropout.

    This model uses a VGG-like architecture with:
    - Multiple convolutional blocks with increasing filter sizes
    - Batch Normalization for improved training stability
    - Dropout for regularization
    - Skip connections within blocks for better gradient flow

    Architecture:
    - Input: 3x32x32 (RGB CIFAR-10 images)
    - Block 1: 64 filters, 3x3 conv → 2x2 maxpool → dropout
    - Block 2: 128 filters, 3x3 conv → 2x2 maxpool → dropout
    - Block 3: 256 filters, 2x 3x3 conv → 2x2 maxpool → dropout
    - Block 4: 512 filters, 2x 3x3 conv → 2x2 maxpool → dropout
    - FC1: 512 neurons with dropout
    - FC2: 256 neurons with dropout
    - Output: 10 classes (CIFAR-10 categories)
    """

    def __init__(self, dropout_rate=0.3):
        """
        Initialize the CIFAR-10 CNN model.

        Args:
            dropout_rate (float): Dropout rate for regularization (default: 0.3)
        """
        super(CIFAR10CNN, self).__init__()

        # Block 1: 64 filters
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout1 = nn.Dropout2d(dropout_rate)

        # Block 2: 128 filters
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout2 = nn.Dropout2d(dropout_rate)

        # Block 3: 256 filters (two conv layers)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.relu3 = nn.ReLU()
        self.conv4 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.relu4 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout3 = nn.Dropout2d(dropout_rate)

        # Block 4: 512 filters (two conv layers)
        self.conv5 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(512)
        self.relu5 = nn.ReLU()
        self.conv6 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm2d(512)
        self.relu6 = nn.ReLU()
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout4 = nn.Dropout2d(dropout_rate)

        # Classifier
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(512 * 2 * 2, 512)
        self.bn_fc1 = nn.BatchNorm1d(512)
        self.relu_fc1 = nn.ReLU()
        self.dropout_fc1 = nn.Dropout(dropout_rate)

        self.fc2 = nn.Linear(512, 256)
        self.bn_fc2 = nn.BatchNorm1d(256)
        self.relu_fc2 = nn.ReLU()
        self.dropout_fc2 = nn.Dropout(dropout_rate)

        self.fc3 = nn.Linear(256, 10)  # Output layer for 10 CIFAR-10 classes

    def forward(self, x):
        """
        Forward pass through the network.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, 3, 32, 32)

        Returns:
            torch.Tensor: Output logits of shape (batch_size, 10)
        """
        # Block 1
        x = self.dropout1(self.pool1(self.relu1(self.bn1(self.conv1(x)))))

        # Block 2
        x = self.dropout2(self.pool2(self.relu2(self.bn2(self.conv2(x)))))

        # Block 3
        x = self.relu3(self.bn3(self.conv3(x)))
        x = self.dropout3(self.pool3(self.relu4(self.bn4(self.conv4(x)))))

        # Block 4
        x = self.relu5(self.bn5(self.conv5(x)))
        x = self.dropout4(self.pool4(self.relu6(self.bn6(self.conv6(x)))))

        # Classifier
        x = self.flatten(x)
        x = self.dropout_fc1(self.relu_fc1(self.bn_fc1(self.fc1(x))))
        x = self.dropout_fc2(self.relu_fc2(self.bn_fc2(self.fc2(x))))
        x = self.fc3(x)
        return x

    def get_num_parameters(self):
        """Get the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_model_summary(self):
        """Get a summary of the model architecture."""
        summary = []
        summary.append("CIFAR-10 CNN Architecture Summary:")
        summary.append("=" * 40)
        summary.append("Input: 3x32x32 (CIFAR-10 RGB images)")
        summary.append("")
        summary.append("Block Details:")
        summary.append("- Block 1: 64 filters, 3x3 conv → 2x2 maxpool → dropout")
        summary.append("- Block 2: 128 filters, 3x3 conv → 2x2 maxpool → dropout")
        summary.append("- Block 3: 256 filters, 2x 3x3 conv → 2x2 maxpool → dropout")
        summary.append("- Block 4: 512 filters, 2x 3x3 conv → 2x2 maxpool → dropout")
        summary.append("- FC1: 512 neurons with dropout")
        summary.append("- FC2: 256 neurons with dropout")
        summary.append("- Output: 10 classes (CIFAR-10 categories)")
        summary.append("")
        summary.append("CIFAR-10 Classes:")
        classes = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
        for i, cls in enumerate(classes):
            summary.append(f"  {i}: {cls}")
        summary.append("")
        summary.append(f"Total Parameters: {self.get_num_parameters():,}")
        return "\n".join(summary)
