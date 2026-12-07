"""VGG16bn CIFAR baseline del repositorio del artículo WA."""

from pathlib import Path
import sys

WA_REPRO_ROOT = Path(__file__).resolve().parents[1]
if str(WA_REPRO_ROOT) not in sys.path:
    sys.path.insert(0, str(WA_REPRO_ROOT))

from wa_repro.models import build_model

MODEL_NAME = "VGG16bn"
CONFIG_PATH = Path(__file__).with_name("config.json")


def VGG16bn(dataset="cifar10"):
    return build_model(MODEL_NAME, dataset, "vgg")


if __name__ == "__main__":
    from wa_repro.cli import train_main
    train_main(MODEL_NAME, CONFIG_PATH, ["--dry-run", *sys.argv[1:]])
