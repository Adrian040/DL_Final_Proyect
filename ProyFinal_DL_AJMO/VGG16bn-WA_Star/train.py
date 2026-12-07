"""Entrena y evalúa VGG16bn-WA_Star; ver README.md."""

from main import CONFIG_PATH, MODEL_NAME
from wa_repro.cli import train_main


if __name__ == "__main__":
    train_main(MODEL_NAME, CONFIG_PATH)
