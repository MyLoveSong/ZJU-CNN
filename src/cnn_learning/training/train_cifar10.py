"""
CIFAR-10 Training Module

Training pipeline for CIFAR-10 image classification using deep CNN.
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from loguru import logger
import torchvision.transforms as transforms

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from cnn_learning.models.cifar_cnn import CIFAR10CNN
from cnn_learning.utils.data_utils import LocalCIFAR10, get_cifar10_data_loaders, set_seed, save_model
from cnn_learning.utils.visualization import visualize_images, plot_training_history


def setup_distributed():
    """Initialize distributed training."""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])

        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl', init_method='env://')
        return rank, world_size, local_rank
    else:
        return 0, 1, 0


def cleanup_distributed():
    """Clean up distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def get_distributed_data_loaders(data_path, batch_size_train, is_distributed=False, rank=0, world_size=1):
    """Get CIFAR-10 data loaders with enhanced data augmentation."""
    # Enhanced training transforms with data augmentation
    train_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        transforms.RandomErasing(p=0.1)
    ])

    # Test transforms (no augmentation)
    test_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])

    trainset = LocalCIFAR10(data_path=data_path, train=True, transform=train_transform)
    testset = LocalCIFAR10(data_path=data_path, train=False, transform=test_transform)

    if is_distributed:
        train_sampler = DistributedSampler(trainset, num_replicas=world_size, rank=rank, shuffle=True)
        test_sampler = DistributedSampler(testset, num_replicas=world_size, rank=rank, shuffle=False)

        trainloader = torch.utils.data.DataLoader(
            trainset, batch_size=batch_size_train, sampler=train_sampler, num_workers=0
        )
        testloader = torch.utils.data.DataLoader(
            testset, batch_size=batch_size_train * 2, sampler=test_sampler, num_workers=0
        )
    else:
        trainloader = torch.utils.data.DataLoader(
            trainset, batch_size=batch_size_train, shuffle=True, num_workers=0
        )
        testloader = torch.utils.data.DataLoader(
            testset, batch_size=batch_size_train * 2, shuffle=False, num_workers=0
        )

    return trainloader, testloader


def train_model(model, trainloader, criterion, optimizer, scheduler, device, epochs, save_path="./models/cifar_cnn.pth",
                is_distributed=False, rank=0, world_size=1):
    """Train the model and return training history."""
    model.train()
    train_losses = []
    train_accuracies = []

    for epoch in tqdm(range(epochs), desc="Training Epochs", disable=rank != 0):
        if is_distributed:
            trainloader.sampler.set_epoch(epoch)

        running_loss = 0.0
        correct = 0
        total = 0

        for i, data in enumerate(trainloader, 0):
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

            if i % 100 == 99 and rank == 0:  # Print every 100 mini-batches only on rank 0
                logger.info('.3f')

        # Aggregate metrics across all processes
        if is_distributed:
            dist.all_reduce(torch.tensor(running_loss).to(device), op=dist.ReduceOp.SUM)
            dist.all_reduce(torch.tensor(correct).to(device), op=dist.ReduceOp.SUM)
            dist.all_reduce(torch.tensor(total).to(device), op=dist.ReduceOp.SUM)
            running_loss = running_loss.item()
            correct = correct.item()
            total = total.item()

        epoch_loss = running_loss / len(trainloader)
        epoch_acc = 100 * correct / total
        train_losses.append(epoch_loss)
        train_accuracies.append(epoch_acc)

        if rank == 0:
            logger.info('.3f')

        # Step the scheduler
        if scheduler is not None:
            scheduler.step()

    # Save the trained model only on rank 0
    if rank == 0:
        save_model(model, save_path)

    return train_losses, train_accuracies


def train_cifar10(data_path, epochs=20, batch_size=128, lr=0.01, device='auto', seed=42,
                  output_dir='./models', reports_dir='./reports/figs'):
    """
    Train CIFAR-10 model with specified parameters.

    Args:
        data_path (str): Path to CIFAR-10 dataset
        epochs (int): Number of training epochs
        batch_size (int): Batch size for training
        lr (float): Learning rate
        device (str): Device to use ('auto', 'cuda', 'cpu')
        seed (int): Random seed
        output_dir (str): Output directory for models
        reports_dir (str): Output directory for reports

    Returns:
        dict: Training results and metrics
    """
    # Setup distributed training
    rank, world_size, local_rank = setup_distributed()
    is_distributed = world_size > 1

    # Set random seed
    set_seed(seed)

    # Setup device
    if device == 'auto':
        if is_distributed:
            device = torch.device(f'cuda:{local_rank}')
        else:
            device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device if torch.cuda.is_available() else 'cpu')

    if rank == 0:
        logger.info(f"Using device: {device}, Distributed: {is_distributed}, World size: {world_size}")

    # Create output directories (only on rank 0)
    if rank == 0:
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(reports_dir, exist_ok=True)

    # Load data
    if rank == 0:
        logger.info("Loading CIFAR-10 data...")
    trainloader, testloader = get_distributed_data_loaders(
        data_path, batch_size, is_distributed, rank, world_size
    )

    # Visualize sample images (only on rank 0)
    if rank == 0:
        logger.info("Generating sample images...")
        visualize_images(trainloader, testloader, reports_dir)

    # Initialize model, loss, and optimizer
    model = CIFAR10CNN(dropout_rate=0.4)
    model.to(device)

    if is_distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    # Use SGD with momentum and weight decay for better generalization
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)

    # Learning rate scheduler with warmup and cosine annealing
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    if rank == 0:
        logger.info("Starting training...")
        logger.info(f"Model: {model.__class__.__name__}")
        logger.info(f"Parameters: {model.get_num_parameters():,}")
        print(model.get_model_summary())

    # Train the model
    losses, accuracies = train_model(
        model, trainloader, criterion, optimizer, scheduler, device, epochs,
        save_path=os.path.join(output_dir, 'cifar_cnn.pth'),
        is_distributed=is_distributed, rank=rank, world_size=world_size
    )

    # Plot training history (only on rank 0)
    if rank == 0:
        plot_training_history(losses, accuracies,
                             save_path=os.path.join(reports_dir, 'cifar_training_history.png'))
        logger.info("Training completed!")

    # Clean up distributed training
    if is_distributed:
        cleanup_distributed()

    # Return training results
    results = {
        'model_name': 'CIFAR-10 CNN',
        'dataset': 'CIFAR-10',
        'epochs': epochs,
        'batch_size': batch_size,
        'learning_rate': lr,
        'final_loss': losses[-1] if losses else None,
        'final_accuracy': accuracies[-1] if accuracies else None,
        'training_losses': losses,
        'training_accuracies': accuracies,
        'parameters': model.get_num_parameters(),
        'device': str(device)
    }

    return results


def main():
    parser = argparse.ArgumentParser(description='Train CIFAR-10 CNN')
    parser.add_argument('--epochs', type=int, default=20, help='Number of training epochs')
    parser.add_argument('--batch', type=int, default=128, help='Batch size for training')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate')
    parser.add_argument('--device', type=str, default='auto', help='Device to use (auto, cuda:0, cpu, etc.)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--data_path', type=str, default='../../data/CIFAR-10', help='Path to CIFAR-10 data')
    parser.add_argument('--output_dir', type=str, default='../../models', help='Output directory for model')
    parser.add_argument('--reports_dir', type=str, default='../../reports/figs', help='Output directory for figures')

    args = parser.parse_args()

    # Run training
    results = train_cifar10(
        data_path=args.data_path,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        device=args.device,
        seed=args.seed,
        output_dir=args.output_dir,
        reports_dir=args.reports_dir
    )

    # Print final results
    print("\n" + "="*50)
    print("TRAINING COMPLETED")
    print("="*50)
    print(".3f")
    print(".2f")
    print(",.0f")
    print("="*50)


if __name__ == '__main__':
    main()
