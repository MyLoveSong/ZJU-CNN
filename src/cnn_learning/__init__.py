"""
CNN Learning: A Comprehensive CNN Implementation for MNIST and CIFAR-10

This package provides complete CNN implementations including:
- Enhanced LeNet-5 for MNIST digit recognition
- Custom deep CNN for CIFAR-10 image classification
- Training pipelines with data augmentation
- Evaluation and visualization tools
- Comprehensive experiment tracking

Author: Ricardo (GitHub: LoveSong)
"""

__version__ = "1.0.0"
__author__ = "Ricardo"
__email__ = "your.email@example.com"

from . import models, training, evaluation, utils

__all__ = ["models", "training", "evaluation", "utils"]
