"""Variante independiente de WA con sumas sustituibles por star operation.

Referencia: TRillionZxY/WaveletAttention, DWT/DWT_layer.py y
models/attentions/wa_module.py (arXiv:2201.09271).
Se conservan sus filtros rec_lo/rec_hi, su orden LL/LH/HL/HH y sus
bordes equivalentes a extensión por ceros; no se fuerza el uso de CUDA.
Las sustituciones por productos son experimentales y no provienen del artículo.
"""

import pywt
import torch
from torch import nn
from torch.nn import functional as F


class DWT2D(nn.Module):
    """DWT por canal: [B,C,H,W] -> cuatro subbandas [B,C,H/2,W/2].

    Para entradas pares, padding=(longitud_filtro-2)//2 por lado y stride=2
    conservan exactamente la mitad de cada dimensión, sin recortar/reescalar.
    PyWavelets solo proporciona los coeficientes al construir el módulo;
    el forward completo y su gradiente se calculan con tensores PyTorch.
    """

    def __init__(self, wavelet="haar"):
        super().__init__()
        wavelet_filters = pywt.Wavelet(wavelet)
        # La referencia usa coeficientes de reconstrucción en correlación,
        # sin invertirlos; se conserva esa convención también para biortogonales.
        low = torch.tensor(wavelet_filters.rec_lo, dtype=torch.float32)
        high = torch.tensor(wavelet_filters.rec_hi, dtype=torch.float32)
        filters = torch.stack([
            torch.outer(low, low), torch.outer(low, high),
            torch.outer(high, low), torch.outer(high, high),
        ]).unsqueeze(1)
        self.register_buffer("filters", filters)
        self.padding = (len(low) - 2) // 2

    def forward(self, x):
        batch, channels, height, width = x.shape
        # Tratar cada canal como una muestra evita mezclar canales o repetir filtros.
        bands = F.conv2d(
            x.reshape(batch * channels, 1, height, width),
            self.filters.to(device=x.device, dtype=x.dtype),
            stride=2, padding=self.padding,
        )
        bands = bands.reshape(batch, channels, 4, bands.shape[-2], bands.shape[-1])
        return bands.unbind(dim=2)  # LL, LH (baja en filas), HL, HH.


class WaveletAttention(nn.Module):
    """Sustituye un pooling; use_attention=False devuelve exactamente LL.

    return_ll=True devuelve (salida, LL) para usar LL en una conexión residual.
    Sin atención, ambas salidas son LL; por defecto se devuelve un solo tensor.
    Los dos interruptores StarOp son independientes y por defecto están apagados.
    La multiplicación es elemento a elemento y PyTorch calcula sus gradientes.
    """

    def __init__(self, wavelet="haar", use_attention=True, return_ll=False, *,
                 replace_lh_hl_sum_to_star=False, replace_final_sum_to_star=False):
        super().__init__()
        self.dwt = DWT2D(wavelet)
        self.use_attention = use_attention
        self.return_ll = return_ll
        self.replace_lh_hl_sum_to_star = replace_lh_hl_sum_to_star
        self.replace_final_sum_to_star = replace_final_sum_to_star

    def forward(self, x):
        x_ll, x_lh, x_hl, x_hh = self.dwt(x)
        if not self.use_attention:
            return (x_ll, x_ll) if self.return_ll else x_ll

        D = x_lh * x_hl if self.replace_lh_hl_sum_to_star else x_lh + x_hl
        A = torch.softmax(D, dim=1)
        attended = x_ll * A
        output = x_ll * attended if self.replace_final_sum_to_star else x_ll + attended
        return (output, x_ll) if self.return_ll else output
