from importlib import metadata

try:
    __version__ = metadata.version("everybox")  # set from the release tag when the package is built
except metadata.PackageNotFoundError:  # a source checkout that is not installed
    __version__ = "0.0.0"

from .assigner import EveryBoxAssigner
from .single_level import single_level_model
from .ultralytics_trainer import EveryBoxTrainer, TALTrainer

__all__ = ["EveryBoxAssigner", "EveryBoxTrainer", "TALTrainer", "single_level_model"]
