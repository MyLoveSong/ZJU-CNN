"""
Data Utilities Module

Contains dataset loaders and data processing utilities.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from loguru import logger
import gzip
import numpy as np
import os
from torch.utils.data import Dataset


class LocalMNIST(Dataset):
    """Custom MNIST dataset loader using local files."""

    def __init__(self, data_path, train=True, transform=None):
        self.transform = transform
        self.train = train

        if train:
            images_file = os.path.join(data_path, 'train-images-idx3-ubyte.gz')
            labels_file = os.path.join(data_path, 'train-labels-idx1-ubyte.gz')
        else:
            images_file = os.path.join(data_path, 't10k-images-idx3-ubyte.gz')
            labels_file = os.path.join(data_path, 't10k-labels-idx1-ubyte.gz')

        # Load images
        with gzip.open(images_file, 'rb') as f:
            images = np.frombuffer(f.read(), np.uint8, offset=16)
        images = images.reshape(-1, 28, 28).astype(np.float32) / 255.0

        # Load labels
        with gzip.open(labels_file, 'rb') as f:
            labels = np.frombuffer(f.read(), np.uint8, offset=8)

        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label


class LocalCIFAR10(Dataset):
    """Custom CIFAR-10 dataset loader using local files."""

    def __init__(self, data_path, train=True, transform=None):
        self.transform = transform
        self.train = train

        if train:
            # Load all training batches
            data_list = []
            labels_list = []
            for i in range(1, 6):
                batch_file = os.path.join(data_path, f'data_batch_{i}')
                batch = self._unpickle(batch_file)
                data_list.append(batch[b'data'])
                labels_list.extend(batch[b'labels'])

            images = np.vstack(data_list)
            labels = np.array(labels_list)
        else:
            # Load test batch
            test_batch = self._unpickle(os.path.join(data_path, 'test_batch'))
            images = test_batch[b'data']
            labels = np.array(test_batch[b'labels'])

        # Reshape images to (N, 3, 32, 32) then transpose to (N, 32, 32, 3)
        images = images.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).astype(np.float32) / 255.0
        self.images = images
        self.labels = labels

    def _unpickle(self, file):
        """Unpickle CIFAR-10 batch file."""
        import pickle
        with open(file, 'rb') as fo:
            dict_data = pickle.load(fo, encoding='bytes')
        return dict_data

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label


def get_mnist_data_loaders(data_path, batch_size_train=64, batch_size_test=128):
    """Get MNIST train and test data loaders."""
    import torchvision.transforms as transforms

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    trainset = LocalMNIST(data_path=data_path, train=True, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size_train,
                                             shuffle=True, num_workers=0)

    testset = LocalMNIST(data_path=data_path, train=False, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size_test,
                                             shuffle=False, num_workers=0)

    return trainloader, testloader


def get_cifar10_data_loaders(data_path, batch_size_train=64, batch_size_test=128):
    """Get CIFAR-10 train and test data loaders."""
    import torchvision.transforms as transforms

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])

    trainset = LocalCIFAR10(data_path=data_path, train=True, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size_train,
                                             shuffle=True, num_workers=0)

    testset = LocalCIFAR10(data_path=data_path, train=False, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size_test,
                                             shuffle=False, num_workers=0)

    return trainloader, testloader


def save_model(model, path):
    """Save model state dict."""
    torch.save(model.state_dict(), path)
    logger.info(f"Model saved to {path}")


def load_model(model, path, device):
    """Load model state dict."""
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    logger.info(f"Model loaded from {path}")
    return model


def set_seed(seed=42):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
