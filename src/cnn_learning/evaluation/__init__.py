"""
Evaluation Module

Contains evaluation and testing utilities for trained CNN models.
"""

from .eval_mnist import evaluate_mnist
from .eval_cifar10 import evaluate_cifar10

__all__ = ["evaluate_mnist", "evaluate_cifar10"]
