"""
Configuration management for training and evaluation.
"""

from dataclasses import dataclass
from pathlib import Path
import yaml
import logging


@dataclass
class FaceIDConfig:
    """
    Configuration for FaceID RGBD training and evaluation.

    All parameters match the original notebook exactly.
    """

    # Dataset paths
    dataset_root: str = ""  # Will be set to BIWI faces_0 path

    # Image dimensions
    image_height: int = 200
    image_width: int = 200
    channels: int = 4  # RGBD (3 for RGB + 1 for depth)

    # Training split (first N identities for train, rest for val)
    num_train_identities: int = 18  # identities 01-18
    num_val_identities: int = 6     # identities 19-24

    # Training hyperparameters
    batch_size_train: int = 16
    batch_size_val: int = 4
    epochs: int = 50
    steps_per_epoch: int = 30
    validation_steps: int = 20
    learning_rate: float = 0.001

    # Loss function
    margin: float = 1.0  # Contrastive loss margin

    # Evaluation
    eval_threshold: float = 0.5  # Distance threshold for same/different decision
    eval_num_pairs: int = 200    # Number of pairs per class for evaluation

    # Output paths
    output_dir: str = "outputs"
    checkpoint_dir: str = "checkpoints"
    plots_dir: str = "plots"

    # Reproducibility
    seed: int = 42

    # Model architecture (SqueezeNet-inspired)
    embedding_dim: int = 128
    dropout_rate: float = 0.2

    def __post_init__(self):
        """Create output directories if they don't exist."""
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        Path(self.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        Path(self.plots_dir).mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "FaceIDConfig":
        """
        Load configuration from YAML file.

        Args:
            yaml_path: Path to YAML configuration file

        Returns:
            FaceIDConfig instance
        """
        logging.info(f"Loading config from {yaml_path}")

        with open(yaml_path, "r") as f:
            config_dict = yaml.safe_load(f)

        return cls(**config_dict)

    def to_yaml(self, yaml_path: str) -> None:
        """
        Save configuration to YAML file.

        Args:
            yaml_path: Path to save YAML configuration
        """
        logging.info(f"Saving config to {yaml_path}")

        # Convert dataclass to dict
        config_dict = {
            k: str(v) if isinstance(v, Path) else v
            for k, v in self.__dict__.items()
        }

        with open(yaml_path, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)
