"""
Training Module

Contains training pipelines and utilities for CNN models.
"""

from .train_mnist import train_mnist
from .train_cifar10 import train_cifar10

__all__ = ["train_mnist", "train_cifar10"]
