"""Construcción del baseline y las variantes WA de VGG16bn para CIFAR.

La arquitectura e inicialización se definen una sola vez en vgg.py.
WA normal y WA_Star usan el mismo módulo local con distintos interruptores.
"""

from functools import partial

from .vgg import VGG16BN

STAR_OPTIONS = ("replace_lh_hl_sum_to_star", "replace_final_sum_to_star")


def uses_wa(model_name):
    return model_name == "VGG16bn-WA_Star"


def star_options(config):
    """Recupera los interruptores para construir o restaurar la misma variante."""
    return {key: config[key] for key in STAR_OPTIONS if key in config}


def build_model(model_name, dataset="cifar10", block_type="vgg", *,
                wa_layers=(), wavelet=None,
                replace_lh_hl_sum_to_star=False, replace_final_sum_to_star=False):
    """Crea VGG16bn; las variantes WA reemplazan siempre los cinco pooling.

    block_type y wa_layers conservan los metadatos de las configuraciones.
    Los dos interruptores en False equivalen a la atención WA original.
    """
    if model_name not in {"VGG16bn", "VGG16bn-WA_Star"}:
        raise ValueError(f"Modelo no soportado: {model_name}")
    if dataset not in {"cifar10", "cifar100"} or block_type != "vgg":
        raise ValueError("Usa cifar10 o cifar100 con block_type=vgg.")
    wa_factory = None
    if uses_wa(model_name):
        from Wavelet.WA import WaveletAttention

        wa_factory = partial(
            WaveletAttention, wavelet=wavelet or "haar", use_attention=True,
            return_ll=False, replace_lh_hl_sum_to_star=replace_lh_hl_sum_to_star,
            replace_final_sum_to_star=replace_final_sum_to_star,
        )
    elif wavelet is not None or replace_lh_hl_sum_to_star or replace_final_sum_to_star:
        raise ValueError("El baseline no usa wavelet ni interruptores StarOp.")
    return VGG16BN(10 if dataset == "cifar10" else 100, wa_factory=wa_factory)
