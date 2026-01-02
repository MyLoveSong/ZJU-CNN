# Contributing to CNN Learning

Thank you for your interest in contributing to CNN Learning! We welcome contributions from the community.

## 🚀 How to Contribute

### Development Process

1. **Fork the repository** on GitHub
2. **Clone your fork** locally
   ```bash
   git clone https://github.com/your-username/cnn-learning.git
   cd cnn-learning
   ```
3. **Create a feature branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```
4. **Set up development environment**
   ```bash
   pip install -e ".[dev]"
   ```
5. **Make your changes** following our coding standards
6. **Run tests and linting**
   ```bash
   pytest
   black src/
   isort src/
   mypy src/
   ```
7. **Commit your changes**
   ```bash
   git commit -m "Add your descriptive commit message"
   ```
8. **Push to your fork**
   ```bash
   git push origin feature/your-feature-name
   ```
9. **Create a Pull Request** on GitHub

### Coding Standards

- **Python Version**: Use Python 3.8+ features
- **Code Style**: Follow PEP 8 with Black formatting
- **Type Hints**: Include type annotations for all functions
- **Documentation**: Add docstrings to all modules, classes, and functions
- **Imports**: Use absolute imports, sort with isort

### Code Quality Checks

Before submitting a PR, ensure:

```bash
# Run all quality checks
black --check src/
isort --check-only src/
mypy src/
flake8 src/
pytest --cov=cnn_learning
```

### Testing

- Add unit tests for new functionality
- Maintain test coverage above 80%
- Test both CPU and GPU code paths when applicable
- Include integration tests for training pipelines

## 🐛 Reporting Issues

When reporting bugs, please include:

- **Python version** and **PyTorch version**
- **Operating system**
- **GPU/CPU information**
- **Steps to reproduce** the issue
- **Expected vs actual behavior**
- **Error messages and stack traces**

## 💡 Feature Requests

For feature requests:

- **Check existing issues** to avoid duplicates
- **Describe the problem** you're trying to solve
- **Explain your proposed solution**
- **Consider backward compatibility**

## 📝 Documentation

- Update docstrings for any modified functions
- Add examples for new features
- Update README.md if needed
- Include type hints for all parameters

## 🤝 Code Review Process

- All PRs require review before merging
- Maintainers will provide feedback within 1-2 business days
- Address review comments and update PR accordingly
- Once approved, a maintainer will merge your PR

## 🎯 Areas for Contribution

### High Priority
- Performance optimizations
- Additional model architectures
- Better data augmentation techniques
- Improved visualization tools

### Medium Priority
- Unit tests expansion
- Documentation improvements
- CI/CD pipeline enhancements
- Docker containerization

### Low Priority
- Jupyter notebook examples
- Additional evaluation metrics
- Model compression techniques
- Deployment scripts

## 📜 License

By contributing to this project, you agree that your contributions will be licensed under the same MIT License that covers the project.

## 📞 Getting Help

- **Issues**: Use GitHub issues for bugs and feature requests
- **Discussions**: Use GitHub discussions for questions and general discussion
- **Email**: Contact maintainers directly for sensitive matters

Thank you for contributing to CNN Learning! 🎉
