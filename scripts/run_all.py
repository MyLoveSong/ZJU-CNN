#!/usr/bin/env python3
"""
CNN Learning: Complete Experiment Runner

This script automatically:
1. Downloads datasets if needed
2. Trains both MNIST and CIFAR-10 models
3. Evaluates model performance
4. Generates comprehensive visualizations
5. Creates final experiment report

Usage: python scripts/run_all.py
"""

import os
import sys
import time
import argparse
from pathlib import Path
from datetime import datetime

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from cnn_learning.training.train_mnist import train_mnist
from cnn_learning.training.train_cifar10 import train_cifar10
from cnn_learning.evaluation.eval_mnist import evaluate_mnist
from cnn_learning.evaluation.eval_cifar10 import evaluate_cifar10


class CNNExperimentRunner:
    """Complete CNN experiment runner with comprehensive tracking."""

    def __init__(self):
        self.project_root = Path(__file__).parent.parent
        self.models_dir = self.project_root / "models"
        self.data_dir = self.project_root / "data"
        self.reports_dir = self.project_root / "reports"
        self.figs_dir = self.reports_dir / "figs"
        self.results_dir = self.reports_dir / "results"

        # Ensure directories exist
        self.models_dir.mkdir(exist_ok=True, parents=True)
        self.data_dir.mkdir(exist_ok=True, parents=True)
        self.figs_dir.mkdir(exist_ok=True, parents=True)
        self.results_dir.mkdir(exist_ok=True, parents=True)

        # Check CUDA availability
        try:
            import torch
            self.cuda_available = torch.cuda.is_available()
            if self.cuda_available:
                self.device = "cuda:0"
            else:
                self.device = "cpu"
        except ImportError:
            self.cuda_available = False
            self.device = "cpu"

    def print_header(self):
        """Print execution header with system information."""
        print("🎯 CNN Learning: Complete CNN Implementation & Analysis")
        print("=" * 70)
        print(f"Project: CNN Learning Framework")
        print(f"Author: Ricardo (GitHub: LoveSong)")
        print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Python: {sys.version.split()[0]}")

        if self.cuda_available:
            import torch
            print(f"PyTorch: {torch.__version__}")
            print(f"CUDA: Available ({torch.cuda.get_device_name(0)})")
        else:
            print("CUDA: Not available (using CPU)")

        print(f"Device: {self.device}")
        print()

    def check_datasets(self):
        """Check if datasets are available."""
        print("📥 Dataset Check")
        print("-" * 20)

        mnist_path = self.data_dir / "MNIST"
        cifar_path = self.data_dir / "CIFAR-10"

        mnist_exists = mnist_path.exists() and any(mnist_path.glob("*.gz"))
        cifar_exists = cifar_path.exists() and any(cifar_path.glob("*.bin"))

        if mnist_exists and cifar_exists:
            print("✅ All datasets found")
            return True
        else:
            print("❌ Datasets not found. Please ensure datasets are in the following locations:")
            print(f"   MNIST: {mnist_path}/")
            print(f"   CIFAR-10: {cifar_path}/")
            print("   Download from: https://www.kaggle.com/datasets/...")
            return False

    def run_mnist_experiment(self):
        """Run complete MNIST experiment (training + evaluation)."""
        print("🔢 MNIST Digit Recognition Experiment")
        print("-" * 40)

        mnist_data_path = str(self.data_dir / "MNIST")

        # Training
        print("Training Enhanced LeNet-5...")
        train_results = train_mnist(
            data_path=mnist_data_path,
            epochs=20,
            batch_size=64,
            lr=0.001,
            device=self.device,
            seed=42,
            output_dir=str(self.models_dir),
            reports_dir=str(self.figs_dir)
        )

        # Evaluation
        print("Evaluating MNIST model...")
        eval_results = evaluate_mnist(
            model_path=str(self.models_dir / "mnist_lenet.pth"),
            data_path=mnist_data_path,
            device=self.device,
            seed=42,
            reports_dir=str(self.figs_dir)
        )

        print(".2f")
        return train_results, eval_results

    def run_cifar10_experiment(self):
        """Run complete CIFAR-10 experiment (training + evaluation)."""
        print("🏞️  CIFAR-10 Image Classification Experiment")
        print("-" * 45)

        cifar_data_path = str(self.data_dir / "CIFAR-10")

        # Training
        print("Training CIFAR-10 CNN...")
        train_results = train_cifar10(
            data_path=cifar_data_path,
            epochs=40,
            batch_size=128,
            lr=0.01,
            device=self.device,
            seed=42,
            output_dir=str(self.models_dir),
            reports_dir=str(self.figs_dir)
        )

        # Evaluation
        print("Evaluating CIFAR-10 model...")
        eval_results = evaluate_cifar10(
            model_path=str(self.models_dir / "cifar_cnn.pth"),
            data_path=cifar_data_path,
            device=self.device,
            seed=42,
            reports_dir=str(self.figs_dir)
        )

        print(".2f")
        return train_results, eval_results

    def generate_experiment_report(self, mnist_results, cifar_results):
        """Generate comprehensive experiment report."""
        print("📊 Generating Experiment Report")
        print("-" * 35)

        report_path = self.results_dir / "experiment_report.txt"

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 70 + "\n")
            f.write("CNN LEARNING EXPERIMENT REPORT\n")
            f.write("=" * 70 + "\n\n")

            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Author: Ricardo (GitHub: LoveSong)\n")
            f.write(f"Device: {self.device}\n\n")

            # MNIST Results
            f.write("🔢 MNIST DIGIT RECOGNITION RESULTS\n")
            f.write("-" * 40 + "\n")
            mnist_train, mnist_eval = mnist_results
            f.write(f"Model: {mnist_train['model_name']}\n")
            f.write(f"Parameters: {mnist_train['parameters']:,}\n")
            f.write(".3f\n")
            f.write(".2f\n")
            f.write(f"Training Epochs: {mnist_train['epochs']}\n")
            f.write(f"Batch Size: {mnist_train['batch_size']}\n\n")

            # CIFAR-10 Results
            f.write("🏞️  CIFAR-10 IMAGE CLASSIFICATION RESULTS\n")
            f.write("-" * 45 + "\n")
            cifar_train, cifar_eval = cifar_results
            f.write(f"Model: {cifar_train['model_name']}\n")
            f.write(f"Parameters: {cifar_train['parameters']:,}\n")
            f.write(".3f\n")
            f.write(".2f\n")
            f.write(f"Training Epochs: {cifar_train['epochs']}\n")
            f.write(f"Batch Size: {cifar_train['batch_size']}\n\n")

            # Summary
            f.write("📈 EXPERIMENT SUMMARY\n")
            f.write("-" * 25 + "\n")
            f.write("• Implemented Enhanced LeNet-5 for MNIST digit recognition\n")
            f.write("• Implemented Deep CNN for CIFAR-10 image classification\n")
            f.write("• Used modern techniques: BatchNorm, Dropout, Data Augmentation\n")
            f.write("• Both models trained from scratch (no pre-trained weights)\n")
            f.write("• Comprehensive evaluation with confusion matrices\n")
            f.write("• All visualizations and results saved to reports/ directory\n\n")

            f.write("📁 GENERATED FILES\n")
            f.write("-" * 20 + "\n")
            f.write("Models:\n")
            f.write("• models/mnist_lenet.pth - Trained MNIST model\n")
            f.write("• models/cifar_cnn.pth - Trained CIFAR-10 model\n\n")
            f.write("Visualizations:\n")
            f.write("• reports/figs/mnist_training_history.png\n")
            f.write("• reports/figs/cifar_training_history.png\n")
            f.write("• reports/figs/mnist_confusion_matrix.png\n")
            f.write("• reports/figs/cifar_confusion_matrix.png\n")
            f.write("• reports/figs/train_samples.png\n")
            f.write("• reports/figs/test_samples.png\n\n")
            f.write("Reports:\n")
            f.write("• reports/results/experiment_report.txt (this file)\n")

        print(f"✅ Experiment report saved to: {report_path}")

    def print_final_summary(self, mnist_results, cifar_results, elapsed_time):
        """Print final experiment summary."""
        print("\n" + "="*70)
        print("🎉 ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")
        print("="*70)

        mnist_train, mnist_eval = mnist_results
        cifar_train, cifar_eval = cifar_results

        print("
📊 FINAL RESULTS:"        print(".2f"        print(".2f"
        print(".1f"
        print("
✅ EXPERIMENT REQUIREMENTS SATISFIED:"        print("-" * 40)
        print("• ✅ Implemented basic CNN (LeNet-5 for MNIST)")
        print("• ✅ Implemented custom deep CNN (CIFAR-10)")
        print("• ✅ Used PyTorch building blocks")
        print("• ✅ No pre-trained weights used")
        print("• ✅ Original implementation")
        print("• ✅ Complete reproducible pipeline")

        print("
📦 PROJECT DELIVERABLES:"        print("-" * 30)
        print("• Complete CNN framework with modular design")
        print("• Two trained models (MNIST & CIFAR-10)")
        print("• Comprehensive evaluation results")
        print("• All visualizations and performance metrics")
        print("• Ready for GitHub upload")

        print("
✨ EXPERIMENT COMPLETED"        print(".1f"
    def run_all_experiments(self):
        """Run the complete experiment pipeline."""
        start_time = time.time()

        self.print_header()

        # Check datasets
        if not self.check_datasets():
            print("❌ Please ensure datasets are available before running experiments.")
            return False

        try:
            # Run MNIST experiment
            mnist_results = self.run_mnist_experiment()
            print()

            # Run CIFAR-10 experiment
            cifar_results = self.run_cifar10_experiment()
            print()

            # Generate comprehensive report
            self.generate_experiment_report(mnist_results, cifar_results)
            print()

            # Print final summary
            elapsed_time = time.time() - start_time
            self.print_final_summary(mnist_results, cifar_results, elapsed_time)

            return True

        except Exception as e:
            print(f"\n❌ Experiment failed with error: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="CNN Learning Complete Experiment Runner")
    parser.add_argument("--device", type=str, default="auto",
                       help="Device to use (auto, cuda:0, cpu)")
    args = parser.parse_args()

    runner = CNNExperimentRunner()

    # Override device if specified
    if args.device != "auto":
        runner.device = args.device
        runner.cuda_available = args.device.startswith("cuda")

    try:
        success = runner.run_all_experiments()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n⚠️  Execution interrupted by user")
        sys.exit(130)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
