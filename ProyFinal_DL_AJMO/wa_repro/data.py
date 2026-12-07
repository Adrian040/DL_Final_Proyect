"""CIFAR oficial: 50 000 train y 10 000 test, sin split adicional."""

import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# cifar_main.py de dev usa estos valores PARA AMBOS datasets.
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.2010)


def get_transform(train):
    operations = []
    if train:
        operations += [transforms.Pad(4, fill=0), transforms.RandomCrop(32),
                       transforms.RandomHorizontalFlip()]
    return transforms.Compose(operations + [
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])


def seed_worker(_worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def get_loader(config, train, device, generator=None):
    dataset_class = {"cifar10": datasets.CIFAR10, "cifar100": datasets.CIFAR100}[
        config["dataset"]]
    dataset = dataset_class(
        root=config["data_dir"], train=train, download=config["download"],
        transform=get_transform(train),
    )
    return DataLoader(
        dataset, batch_size=config["batch_size"] if train else config["eval_batch_size"],
        shuffle=train, drop_last=False, num_workers=config["workers"],
        pin_memory=device.type == "cuda", worker_init_fn=seed_worker,
        generator=generator, persistent_workers=False,
    )
