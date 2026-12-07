"""Evalúa VGG16bn-WA_Star con dataset, wavelet e interruptores del checkpoint."""

from main import MODEL_NAME
from wa_repro.cli import evaluation_main


if __name__ == "__main__":
    evaluation_main(MODEL_NAME)
