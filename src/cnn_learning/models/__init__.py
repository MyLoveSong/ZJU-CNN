"""
CNN Models Module

Contains neural network architectures for various computer vision tasks.
"""

from .lenet import EnhancedLeNet5
from .cifar_cnn import CIFAR10CNN

__all__ = ["EnhancedLeNet5", "CIFAR10CNN"]
