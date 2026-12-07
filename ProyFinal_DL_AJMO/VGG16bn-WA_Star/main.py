"""VGG16bn con WA_Star independiente en los cinco pooling."""

from pathlib import Path
import sys

WA_REPRO_ROOT = Path(__file__).resolve().parents[1]
if str(WA_REPRO_ROOT) not in sys.path:
    sys.path.insert(0, str(WA_REPRO_ROOT))

from wa_repro.models import build_model

MODEL_NAME = "VGG16bn-WA_Star"
CONFIG_PATH = Path(__file__).with_name("config.json")


def VGG16bn_WA_Star(dataset="cifar10", *, wavelet="haar",
                   replace_lh_hl_sum_to_star=True, replace_final_sum_to_star=True):
    return build_model(
        MODEL_NAME, dataset, "vgg", wavelet=wavelet,
        replace_lh_hl_sum_to_star=replace_lh_hl_sum_to_star,
        replace_final_sum_to_star=replace_final_sum_to_star,
    )


if __name__ == "__main__":
    from wa_repro.cli import train_main
    train_main(MODEL_NAME, CONFIG_PATH, ["--dry-run", *sys.argv[1:]])
