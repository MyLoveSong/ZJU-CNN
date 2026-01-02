"""
Setup script for CNN Learning package.
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text(encoding="utf-8")

# Read requirements
with open("requirements.txt", "r", encoding="utf-8") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="cnn-learning",
    version="1.0.0",
    author="Ricardo",
    author_email="your.email@example.com",
    description="A comprehensive CNN implementation for MNIST and CIFAR-10 with modern techniques",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/LoveSong/cnn-learning",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Education",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Education",
    ],
    keywords="cnn, deep-learning, pytorch, mnist, cifar-10, computer-vision",
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "black>=22.0.0",
            "isort>=5.10.0",
            "flake8>=4.0.0",
            "mypy>=1.0.0",
        ],
        "docs": [
            "sphinx>=5.0.0",
            "sphinx-rtd-theme>=1.2.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "cnn-train-mnist=cnn_learning.training.train_mnist:main",
            "cnn-train-cifar=cnn_learning.training.train_cifar10:main",
            "cnn-eval-mnist=cnn_learning.evaluation.eval_mnist:main",
            "cnn-eval-cifar=cnn_learning.evaluation.eval_cifar10:main",
            "cnn-run-all=scripts.run_all:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
