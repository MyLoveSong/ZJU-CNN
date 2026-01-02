"""
LeNet-5 Model Implementation

Enhanced LeNet-5 architecture for MNIST digit recognition with modern improvements.
"""

import torch
import torch.nn as nn


class EnhancedLeNet5(nn.Module):
    """
    Enhanced LeNet-5 CNN architecture for MNIST with BatchNorm and Dropout.

    This model extends the classic LeNet-5 architecture with:
    - Batch Normalization for improved training stability
    - Dropout for regularization
    - Additional convolutional layer for better feature extraction

    Architecture:
    - Input: 1x28x28 (grayscale MNIST images)
    - Conv1: 32 filters, 5x5 kernel, padding=2 → 32x28x28
    - Pool1: 2x2 max pooling → 32x14x14
    - Conv2: 64 filters, 5x5 kernel → 64x10x10
    - Pool2: 2x2 max pooling → 64x5x5
    - Conv3: 128 filters, 3x3 kernel, padding=1 → 128x5x5
    - Pool3: 2x2 max pooling → 128x2x2
    - FC1: 512 neurons with dropout
    - FC2: 128 neurons with dropout
    - Output: 10 classes (digits 0-9)
    """

    def __init__(self, dropout_rate=0.2):
        """
        Initialize the Enhanced LeNet-5 model.

        Args:
            dropout_rate (float): Dropout rate for regularization (default: 0.2)
        """
        super(EnhancedLeNet5, self).__init__()

        # First convolutional block
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5, stride=1, padding=2)  # Input: 1x28x28, Output: 32x28x28
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # Output: 32x14x14
        self.dropout1 = nn.Dropout2d(0.1)

        # Second convolutional block
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, stride=1, padding=0)  # Output: 64x10x10
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # Output: 64x5x5
        self.dropout2 = nn.Dropout2d(0.1)

        # Third convolutional block (additional layer for better feature extraction)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)  # Output: 128x5x5
        self.bn3 = nn.BatchNorm2d(128)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)  # Output: 128x2x2
        self.dropout3 = nn.Dropout2d(0.1)

        # Fully connected layers
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128 * 2 * 2, 256)
        self.bn_fc1 = nn.BatchNorm1d(256)
        self.relu4 = nn.ReLU()
        self.dropout_fc1 = nn.Dropout(dropout_rate)

        self.fc2 = nn.Linear(256, 128)
        self.bn_fc2 = nn.BatchNorm1d(128)
        self.relu5 = nn.ReLU()
        self.dropout_fc2 = nn.Dropout(dropout_rate)

        self.fc3 = nn.Linear(128, 10)  # Output layer for 10 digit classes

    def forward(self, x):
        """
        Forward pass through the network.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, 1, 28, 28)

        Returns:
            torch.Tensor: Output logits of shape (batch_size, 10)
        """
        # Convolutional layers with batch norm, activation, pooling, and dropout
        x = self.dropout1(self.pool1(self.relu1(self.bn1(self.conv1(x)))))
        x = self.dropout2(self.pool2(self.relu2(self.bn2(self.conv2(x)))))
        x = self.dropout3(self.pool3(self.relu3(self.bn3(self.conv3(x)))))

        # Flatten and fully connected layers
        x = self.flatten(x)
        x = self.dropout_fc1(self.relu4(self.bn_fc1(self.fc1(x))))
        x = self.dropout_fc2(self.relu5(self.bn_fc2(self.fc2(x))))
        x = self.fc3(x)
        return x

    def get_num_parameters(self):
        """Get the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_model_summary(self):
        """Get a summary of the model architecture."""
        summary = []
        summary.append("Enhanced LeNet-5 Architecture Summary:")
        summary.append("=" * 40)
        summary.append("Input: 1x28x28 (MNIST grayscale images)")
        summary.append("")
        summary.append("Layer Details:")
        summary.append("- Conv1: 32 filters, 5x5 kernel, padding=2 → 32x28x28")
        summary.append("- Pool1: 2x2 max pooling → 32x14x14")
        summary.append("- Conv2: 64 filters, 5x5 kernel → 64x10x10")
        summary.append("- Pool2: 2x2 max pooling → 64x5x5")
        summary.append("- Conv3: 128 filters, 3x3 kernel, padding=1 → 128x5x5")
        summary.append("- Pool3: 2x2 max pooling → 128x2x2")
        summary.append("- FC1: 512 neurons with dropout")
        summary.append("- FC2: 128 neurons with dropout")
        summary.append("- Output: 10 classes (digits 0-9)")
        summary.append("")
        summary.append(f"Total Parameters: {self.get_num_parameters():,}")
        return "\n".join(summary)
