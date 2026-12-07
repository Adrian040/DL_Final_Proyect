"""Arquitectura y protocolo compartidos por los tres experimentos del proyecto."""

from .models import build_model
from .vgg import VGG16BN

__all__ = ["VGG16BN", "build_model"]
