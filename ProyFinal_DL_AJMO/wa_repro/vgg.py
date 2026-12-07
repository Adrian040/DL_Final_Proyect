"""VGG16bn CIFAR de WaveletAttention, commit dev 9202346e8fc9.

Conserva features/classifier, sesgos e inicialización de models/cifar/vgg.py.
WA sustituye los cinco max-pooling, como attention_type='wad' en upstream.
"""

from torch import nn


class VGG16BN(nn.Module):
    CONVS_PER_STAGE = (2, 2, 3, 3, 3)
    POOL_NAMES = ("pool1", "pool2", "pool3", "pool4", "pool5")

    def __init__(self, num_classes=10, *, wa_factory=None):
        super().__init__()
        layers = []
        self.pool_indices = []
        in_channels = 3
        for width, count in zip((64, 128, 256, 512, 512), self.CONVS_PER_STAGE):
            for _ in range(count):
                layers.extend([
                    nn.Conv2d(in_channels, width, kernel_size=3, padding=1),
                    nn.BatchNorm2d(width),
                    nn.ReLU(inplace=True),
                ])
                in_channels = width
            self.pool_indices.append(len(layers))
            layers.append(wa_factory() if wa_factory is not None else
                          nn.MaxPool2d(kernel_size=2, stride=2))
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Linear(512, 4096), nn.ReLU(inplace=True), nn.Dropout(p=0.5),
            nn.Linear(4096, 4096), nn.ReLU(inplace=True), nn.Dropout(p=0.5),
            nn.Linear(4096, num_classes),
        )
        self._initialize_weights()

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01)
                # Upstream conserva el sesgo inicial de nn.Linear.
        # Los filtros de Wavelet/WA son buffers: no se reinicializan.

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))
