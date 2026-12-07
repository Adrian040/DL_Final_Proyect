"""Evalúa VGG16bn en el test oficial del dataset guardado en el checkpoint."""

from main import MODEL_NAME
from wa_repro.cli import evaluation_main


if __name__ == "__main__":
    evaluation_main(MODEL_NAME)
