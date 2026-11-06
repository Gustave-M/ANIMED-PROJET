"""
Architecture registry: name used in the configs (model.architecture) -> model class.
To add a model: import it here and add it to ARCHITECTURES.
"""
from architectures.miniUNet.miniUNet import MiniUNet2D


ARCHITECTURES = {
    "MiniUNet2D": MiniUNet2D,
}


def get_architecture(name):
    try:
        return ARCHITECTURES[name]
    except KeyError:
        raise ValueError(f"Unknown architecture '{name}', available: {list(ARCHITECTURES)}")
