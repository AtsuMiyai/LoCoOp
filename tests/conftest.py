"""Shared pytest fixtures and configuration for all tests."""

import os
import shutil
import tempfile
from pathlib import Path
from typing import Generator, Dict, Any
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for test files."""
    temp_path = Path(tempfile.mkdtemp())
    try:
        yield temp_path
    finally:
        if temp_path.exists():
            shutil.rmtree(temp_path)


@pytest.fixture
def temp_file(temp_dir: Path) -> Generator[Path, None, None]:
    """Create a temporary file within the temp directory."""
    file_path = temp_dir / "test_file.txt"
    file_path.write_text("test content")
    yield file_path


@pytest.fixture
def mock_config() -> Dict[str, Any]:
    """Provide a mock configuration dictionary."""
    return {
        "model": {
            "name": "test_model",
            "type": "clip",
            "backbone": "RN50",
        },
        "dataset": {
            "name": "test_dataset",
            "root": "/tmp/data",
            "num_classes": 10,
        },
        "training": {
            "batch_size": 32,
            "epochs": 10,
            "learning_rate": 0.001,
            "optimizer": "adam",
        },
        "testing": {
            "batch_size": 64,
            "topk": 5,
        },
    }


@pytest.fixture
def mock_dataset() -> MagicMock:
    """Create a mock dataset object."""
    dataset = MagicMock()
    dataset.num_classes = 10
    dataset.classnames = [f"class_{i}" for i in range(10)]
    dataset.train_x = MagicMock()
    dataset.val = MagicMock()
    dataset.test = MagicMock()
    return dataset


@pytest.fixture
def mock_model() -> MagicMock:
    """Create a mock model object."""
    model = MagicMock()
    model.eval = MagicMock(return_value=None)
    model.train = MagicMock(return_value=None)
    model.parameters = MagicMock(return_value=[])
    return model


@pytest.fixture
def sample_image_tensor() -> MagicMock:
    """Create a mock image tensor."""
    tensor = MagicMock()
    tensor.shape = (3, 224, 224)
    tensor.dtype = "float32"
    return tensor


@pytest.fixture
def sample_text_tokens() -> MagicMock:
    """Create mock text tokens."""
    tokens = MagicMock()
    tokens.shape = (77,)
    tokens.dtype = "int64"
    return tokens


@pytest.fixture
def environment_setup(monkeypatch) -> None:
    """Set up test environment variables."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("TEST_MODE", "true")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")


@pytest.fixture
def clean_imports(monkeypatch) -> None:
    """Clean up imports to ensure fresh module loading."""
    modules_to_remove = [
        "clip_w_local",
        "datasets",
        "trainers",
        "utils",
    ]
    for module in modules_to_remove:
        monkeypatch.delitem(
            __import__("sys").modules,
            module,
            raising=False
        )


@pytest.fixture(autouse=True)
def reset_random_seeds() -> None:
    """Reset random seeds for reproducibility."""
    import random
    try:
        import numpy as np
        np.random.seed(42)
    except ImportError:
        pass
    
    try:
        import torch
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
    except ImportError:
        pass
    
    random.seed(42)


@pytest.fixture
def capture_logs(caplog):
    """Fixture to capture log outputs during tests."""
    with caplog.at_level("DEBUG"):
        yield caplog


@pytest.fixture
def mock_checkpoint_path(temp_dir: Path) -> Path:
    """Create a mock checkpoint file path."""
    checkpoint_dir = temp_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    checkpoint_path = checkpoint_dir / "model_checkpoint.pth"
    return checkpoint_path


@pytest.fixture
def mock_data_loader() -> MagicMock:
    """Create a mock data loader."""
    loader = MagicMock()
    loader.__len__ = MagicMock(return_value=100)
    loader.batch_size = 32
    loader.dataset = MagicMock()
    return loader


@pytest.fixture
def isolated_filesystem(tmp_path) -> Path:
    """Provide an isolated filesystem for file operations."""
    original_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        yield tmp_path
    finally:
        os.chdir(original_cwd)