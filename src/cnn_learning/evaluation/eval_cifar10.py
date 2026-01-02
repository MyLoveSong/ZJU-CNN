"""
CIFAR-10 Evaluation Module

Evaluation and testing utilities for CIFAR-10 CNN model.
"""

import os
import sys
import argparse
import torch
from tqdm import tqdm
from loguru import logger
import numpy as np
from sklearn.metrics import classification_report

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from cnn_learning.models.cifar_cnn import CIFAR10CNN
from cnn_learning.utils.data_utils import get_cifar10_data_loaders, load_model, set_seed
from cnn_learning.utils.visualization import plot_confusion_matrix


def evaluate_model(model, testloader, device):
    """
    Evaluate the model on test data.

    Args:
        model: Trained model
        testloader: Test data loader
        device: Device to run evaluation on

    Returns:
        tuple: (accuracy, predictions, true_labels)
    """
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for data in tqdm(testloader, desc="Evaluating"):
            images, labels = data
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = 100 * correct / total
    return accuracy, np.array(all_preds), np.array(all_labels)


def evaluate_cifar10(model_path, data_path, device='auto', seed=42, reports_dir='./reports/figs'):
    """
    Evaluate CIFAR-10 model and generate comprehensive evaluation results.

    Args:
        model_path (str): Path to trained model
        data_path (str): Path to CIFAR-10 dataset
        device (str): Device to use ('auto', 'cuda', 'cpu')
        seed (int): Random seed
        reports_dir (str): Directory to save evaluation results

    Returns:
        dict: Evaluation results and metrics
    """
    # Set random seed
    set_seed(seed)

    # Setup device
    if device == 'auto':
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device if torch.cuda.is_available() else 'cpu')

    logger.info(f"Using device: {device}")

    # Create output directory
    os.makedirs(reports_dir, exist_ok=True)

    # Load data
    logger.info("Loading CIFAR-10 test data...")
    _, testloader = get_cifar10_data_loaders(data_path, batch_size_test=256)

    # Initialize model
    model = CIFAR10CNN(dropout_rate=0.4)

    # Load trained weights
    model = load_model(model, model_path, device)

    logger.info(f"Model: {model.__class__.__name__}")
    logger.info(f"Parameters: {model.get_num_parameters():,}")

    # Evaluate model
    logger.info("Starting evaluation...")
    accuracy, predictions, true_labels = evaluate_model(model, testloader, device)

    # Generate confusion matrix
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
    plot_confusion_matrix(true_labels, predictions, class_names,
                         save_path=os.path.join(reports_dir, 'cifar_confusion_matrix.png'))

    # Generate classification report
    report = classification_report(true_labels, predictions,
                                 target_names=class_names,
                                 digits=4, output_dict=True)

    # Print results
    logger.info(".2f")
    logger.info("Evaluation completed!")

    # Return comprehensive results
    results = {
        'model_name': 'CIFAR-10 CNN',
        'dataset': 'CIFAR-10',
        'accuracy': accuracy,
        'predictions': predictions,
        'true_labels': true_labels,
        'classification_report': report,
        'confusion_matrix_path': os.path.join(reports_dir, 'cifar_confusion_matrix.png'),
        'parameters': model.get_num_parameters(),
        'device': str(device)
    }

    return results


def main():
    parser = argparse.ArgumentParser(description='Evaluate CIFAR-10 CNN Model')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    parser.add_argument('--data_path', type=str, default='../../data/CIFAR-10', help='Path to CIFAR-10 data')
    parser.add_argument('--device', type=str, default='auto', help='Device to use (auto, cuda:0, cpu, etc.)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--reports_dir', type=str, default='../../reports/figs', help='Output directory for reports')

    args = parser.parse_args()

    # Run evaluation
    results = evaluate_cifar10(
        model_path=args.model,
        data_path=args.data_path,
        device=args.device,
        seed=args.seed,
        reports_dir=args.reports_dir
    )

    # Print final results
    print("\n" + "="*50)
    print("EVALUATION COMPLETED")
    print("="*50)
    print(".2f")
    print("="*50)

    # Print detailed classification report
    print("\nDetailed Classification Report:")
    print("-" * 40)
    for class_name, metrics in results['classification_report'].items():
        if isinstance(metrics, dict):
            print("12s")
            print("12.4f")
            print("12.4f")
            print("12.4f")
            print("12.4f")
            print()


if __name__ == '__main__':
    main()
