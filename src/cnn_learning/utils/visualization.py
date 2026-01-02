"""
Visualization Utilities Module

Contains plotting and visualization functions for CNN training and evaluation.
"""

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
import os
from loguru import logger


def visualize_images(trainloader, testloader, save_path="./"):
    """Visualize sample images from train and test sets."""
    # Set style
    plt.style.use('default')
    sns.set_palette("husl")

    # Visualize training images
    for i, data in enumerate(trainloader, 0):
        images, labels = data
        fig, axs = plt.subplots(4, 4, figsize=(10, 10))
        fig.suptitle('Training Set Samples', fontsize=16, fontweight='bold')

        for row in range(4):
            for col in range(4):
                idx = row * 4 + col
                if idx < len(images):
                    img = images[idx].numpy().squeeze()
                    # Handle both grayscale and RGB images
                    if img.ndim == 2:  # Grayscale (MNIST)
                        axs[row, col].imshow(img, cmap='gray')
                    else:  # RGB (CIFAR-10)
                        # Denormalize for display
                        img = img * np.array([0.2023, 0.1994, 0.2010])[:, None, None] + np.array([0.4914, 0.4822, 0.4465])[:, None, None]
                        img = np.clip(img, 0, 1)
                        axs[row, col].imshow(img.transpose(1, 2, 0))
                    axs[row, col].axis('off')
                    axs[row, col].set_title(f'Label: {labels[idx].item()}', fontsize=8)

        plt.tight_layout()
        plt.savefig(os.path.join(save_path, "train_samples.png"), dpi=300, bbox_inches='tight')
        plt.close()
        break

    # Visualize test images
    for i, data in enumerate(testloader, 0):
        images, labels = data
        fig, axs = plt.subplots(4, 4, figsize=(10, 10))
        fig.suptitle('Test Set Samples', fontsize=16, fontweight='bold')

        for row in range(4):
            for col in range(4):
                idx = row * 4 + col
                if idx < len(images):
                    img = images[idx].numpy().squeeze()
                    # Handle both grayscale and RGB images
                    if img.ndim == 2:  # Grayscale (MNIST)
                        axs[row, col].imshow(img, cmap='gray')
                    else:  # RGB (CIFAR-10)
                        # Denormalize for display
                        img = img * np.array([0.2023, 0.1994, 0.2010])[:, None, None] + np.array([0.4914, 0.4822, 0.4465])[:, None, None]
                        img = np.clip(img, 0, 1)
                        axs[row, col].imshow(img.transpose(1, 2, 0))
                    axs[row, col].axis('off')
                    axs[row, col].set_title(f'Label: {labels[idx].item()}', fontsize=8)

        plt.tight_layout()
        plt.savefig(os.path.join(save_path, "test_samples.png"), dpi=300, bbox_inches='tight')
        plt.close()
        break

    logger.info(f"Sample images saved to {save_path}")


def plot_training_history(losses, accuracies, save_path="./training_history.png"):
    """Plot training loss and accuracy curves."""
    plt.style.use('default')
    sns.set_palette("husl")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Plot loss
    ax1.plot(losses, 'b-', linewidth=2, marker='o', markersize=3, alpha=0.7)
    ax1.set_title('Training Loss', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.legend(['Training Loss'], fontsize=10)

    # Plot accuracy
    ax2.plot(accuracies, 'r-', linewidth=2, marker='s', markersize=3, alpha=0.7)
    ax2.set_title('Training Accuracy', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.legend(['Training Accuracy'], fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Training history plot saved to {save_path}")


def plot_confusion_matrix(y_true, y_pred, class_names, save_path="./confusion_matrix.png"):
    """Plot confusion matrix with seaborn heatmap."""
    plt.style.use('default')

    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    # Create figure
    plt.figure(figsize=(10, 8))

    # Plot heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Number of Samples'})

    plt.title('Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)

    # Rotate x-axis labels for better readability
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Confusion matrix saved to {save_path}")


def plot_model_comparison(results_dict, save_path="./model_comparison.png"):
    """Plot comparison of different models' performance."""
    plt.style.use('default')
    sns.set_palette("husl")

    models = list(results_dict.keys())
    accuracies = [results_dict[model]['accuracy'] for model in models]
    losses = [results_dict[model]['loss'] for model in models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Accuracy comparison
    bars1 = ax1.bar(models, accuracies, color=['skyblue', 'lightcoral', 'lightgreen', 'gold'])
    ax1.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Accuracy (%)', fontsize=12)
    ax1.set_ylim(0, 100)
    ax1.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for bar, acc in zip(bars1, accuracies):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=10)

    # Loss comparison
    bars2 = ax2.bar(models, losses, color=['lightcoral', 'skyblue', 'lightgreen', 'gold'])
    ax2.set_title('Model Loss Comparison', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for bar, loss in zip(bars2, losses):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{loss:.3f}', ha='center', va='bottom', fontsize=10)

    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Model comparison plot saved to {save_path}")


def create_experiment_summary(results_dict, save_path="./experiment_summary.png"):
    """Create a comprehensive experiment summary plot."""
    plt.style.use('default')

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('CNN Learning Experiment Summary', fontsize=18, fontweight='bold', y=0.95)

    models = list(results_dict.keys())

    # Training time comparison
    train_times = [results_dict[model].get('training_time', 0) for model in models]
    axes[0, 0].bar(models, train_times, color='lightblue')
    axes[0, 0].set_title('Training Time (minutes)', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('Time (min)', fontsize=12)
    axes[0, 0].tick_params(axis='x', rotation=45)

    # Model size comparison
    model_sizes = [results_dict[model].get('model_size_mb', 0) for model in models]
    axes[0, 1].bar(models, model_sizes, color='lightgreen')
    axes[0, 1].set_title('Model Size (MB)', fontsize=14, fontweight='bold')
    axes[0, 1].set_ylabel('Size (MB)', fontsize=12)
    axes[0, 1].tick_params(axis='x', rotation=45)

    # Final accuracy comparison
    final_accs = [results_dict[model]['accuracy'] for model in models]
    axes[1, 0].bar(models, final_accs, color='lightcoral')
    axes[1, 0].set_title('Final Test Accuracy (%)', fontsize=14, fontweight='bold')
    axes[1, 0].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1, 0].set_ylim(0, 100)
    axes[1, 0].tick_params(axis='x', rotation=45)

    # Parameters comparison
    params = [results_dict[model].get('parameters', 0) for model in models]
    if params and any(p > 0 for p in params):
        param_labels = [f'{p/1000:.1f}K' if p > 0 else '0' for p in params]
        axes[1, 1].bar(models, params, color='gold')
        axes[1, 1].set_title('Model Parameters', fontsize=14, fontweight='bold')
        axes[1, 1].set_ylabel('Parameters', fontsize=12)
        axes[1, 1].tick_params(axis='x', rotation=45)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Experiment summary saved to {save_path}")
