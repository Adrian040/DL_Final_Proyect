"""Comandos compartidos; cada modelo tiene sus propios puntos de entrada."""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import re
import statistics
import uuid

import torch

from .data import get_loader
from .engine import (PROJECT_ROOT, PROTOCOL, configure_randomness, environment_info,
                     load_checkpoint, run_epoch, save_json, source_hashes,
                     summarize_experiment, train_one)
from .models import STAR_OPTIONS, build_model, star_options, uses_wa
from .vgg import VGG16BN


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Debe ser un entero positivo.")
    return number


def resolve_device(value):
    if value == "auto":
        value = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type not in {"cuda", "cpu"}:
        raise ValueError("Usa cpu o cuda[:indice].")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA no está disponible; usa --device cpu.")
    return device


def validate_config(config):
    if config["dataset"] not in {"cifar10", "cifar100"}:
        raise ValueError("dataset debe ser cifar10 o cifar100.")
    if config["block_type"] != "vgg":
        raise ValueError("VGG16bn usa block_type=vgg.")
    pools = list(VGG16BN.POOL_NAMES) if uses_wa(config["model_name"]) else []
    if config["wa_layers"] != pools:
        raise ValueError(f"VGG16bn tiene posiciones WA fijas: {pools}.")
    if config["model_name"] == "VGG16bn-WA_Star":
        for key in STAR_OPTIONS:
            if not isinstance(config.get(key), bool):
                raise ValueError(f"{key} debe ser true o false en config.json.")
    if uses_wa(config["model_name"]):
        import pywt
        if not isinstance(config.get("wavelet"), str):
            raise ValueError("Los modelos -WA requieren una wavelet, por ejemplo haar o db3.")
        pywt.Wavelet(config["wavelet"])
    elif config.get("wavelet") is not None:
        raise ValueError("Para usar --wavelet, ejecuta train.py de una variante WA o WA_Star.")
    for key in ("epochs", "batch_size", "eval_batch_size"):
        if not isinstance(config[key], int) or config[key] <= 0:
            raise ValueError(f"{key} debe ser un entero positivo.")
    if not isinstance(config["workers"], int) or config["workers"] < 0:
        raise ValueError("workers debe ser un entero >=0.")
    for key in ("learning_rate", "momentum", "weight_decay"):
        if not isinstance(config[key], (int, float)) or not math.isfinite(config[key]):
            raise ValueError(f"{key} debe ser un número finito.")
    if config["learning_rate"] <= 0 or config["weight_decay"] < 0 or config["momentum"] < 0:
        raise ValueError("lr debe ser positivo; momentum y weight_decay, no negativos.")
    if config["lr_schedule"] not in {"repo", "paper"}:
        raise ValueError("lr_schedule debe ser repo o paper.")
    seeds = config["seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Se requiere al menos una semilla y no se permiten duplicados.")
    if any(not isinstance(seed, int) or not 0 <= seed < 2**63 - 1 for seed in seeds):
        raise ValueError("Las semillas deben ser enteros entre 0 y 2**63-2.")


def load_config(config_path, model_name, overrides):
    config = {**PROTOCOL["defaults"], "dataset": "cifar10", "block_type": "vgg",
              "wa_layers": list(VGG16BN.POOL_NAMES) if uses_wa(model_name) else [],
              "wavelet": "haar" if uses_wa(model_name) else None}
    if model_name == "VGG16bn-WA_Star":
        config.update({key: True for key in STAR_OPTIONS})
    local = json.loads(Path(config_path).read_text(encoding="utf-8"))
    unknown = set(local) - set(config)
    if unknown:
        raise ValueError(f"Parámetros desconocidos en config.json: {sorted(unknown)}")
    config.update(local)
    config.update({key: value for key, value in overrides.items() if key in config})
    config["model_name"] = model_name
    validate_config(config)
    # Rutas de JSON relativas a esta entrega; las de CLI se resuelven en cwd.
    for key in ("data_dir", "output_dir"):
        path = Path(config[key]).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path if key in overrides else PROJECT_ROOT / path
        config[key] = str(path.resolve())
    return config


def train_main(model_name, config_path, argv=None):
    parser = argparse.ArgumentParser(
        description=f"{model_name}, protocolo WA. Por defecto: 160 épocas x 3 semillas.",
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument("--config", type=Path, help="JSON de configuración del modelo.")
    parser.add_argument("--dataset", choices=("cifar10", "cifar100"))
    parser.add_argument("--wavelet", help="Familia wavelet de los modelos -WA: haar, bior2.2, db3, etc.")
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seeds", nargs="+", type=int)
    seeds.add_argument("--seed", dest="seeds", type=int, nargs=1)
    for flag in ("epochs", "batch-size", "eval-batch-size"):
        parser.add_argument(f"--{flag}", type=positive_int)
    parser.add_argument("--lr", dest="learning_rate", type=float)
    parser.add_argument("--momentum", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--lr-schedule", choices=("repo", "paper"))
    parser.add_argument("--workers", type=int)
    parser.add_argument("--device", help="auto (default), cpu o cuda:0.")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--no-download", dest="download", action="store_false")
    parser.add_argument("--data-dir", type=str)
    parser.add_argument("--output-dir", type=str, help="Raíz de resultados; se añaden modelo/dataset/run-name.")
    parser.add_argument("--run-name", help="Nombre nuevo de experimento (nunca se sobrescribe).")
    parser.add_argument("--resume", type=Path, help="Ruta a seed_N/last.pth; restaura el protocolo guardado.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Muestra configuración y arquitectura; no descarga ni entrena.")
    args = vars(parser.parse_args(argv))
    device = resolve_device(args.get("device", "auto"))
    if "resume" in args:
        allowed = {"resume", "device", "workers", "data_dir", "download"}
        if set(args) - allowed:
            parser.error("--resume solo se combina con device, workers, data-dir o no-download.")
        path = args["resume"].resolve()
        if path.name != "last.pth":
            parser.error("Reanuda desde last.pth para conservar la historia completa.")
        checkpoint = load_checkpoint(path)
        config = dict(checkpoint["config"])
        if config["model_name"] != model_name:
            parser.error("El checkpoint corresponde a otro modelo.")
        for key in ("workers", "data_dir", "download"):
            if key in args:
                config[key] = args[key]
        config["data_dir"] = str(Path(config["data_dir"]).expanduser().resolve())
        validate_config(config)
        experiment_dir = path.parent.parent
        if not (experiment_dir / "experiment.json").is_file():
            parser.error("Conserva la carpeta del experimento junto con sus checkpoints.")
        train_one(config, path.parent, device, checkpoint)
        summary = summarize_experiment(experiment_dir)
    else:
        config = load_config(args.get("config", config_path), model_name, args)
        destination = Path(config["output_dir"]) / model_name / config["dataset"].upper()
        if args.get("dry_run"):
            model = build_model(model_name, config["dataset"], config["block_type"],
                                wa_layers=config["wa_layers"], wavelet=config.get("wavelet"),
                                **star_options(config))
            architecture = {
                "convs_per_stage": list(model.CONVS_PER_STAGE),
                "active_wa_blocks": ([f"features.{i}" for i in model.pool_indices]
                                     if uses_wa(model_name) else []),
            }
            print(json.dumps({**config, "device": str(device), "destination": str(destination),
                              "parameters": sum(p.numel() for p in model.parameters()),
                              "attention_enabled": uses_wa(model_name),
                              **architecture}, indent=2))
            return
        run_name = args.get("run_name", datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6])
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_name):
            parser.error("run-name debe contener letras ASCII, números, guiones o guiones bajos.")
        experiment_dir = destination / run_name
        experiment_dir.mkdir(parents=True, exist_ok=False)
        save_json(experiment_dir / "experiment.json", {
            "config": config, "seeds": config["seeds"], "protocol": PROTOCOL,
            "environment": environment_info(device), "source_sha256": source_hashes(),
        })
        print(f"Resultados: {experiment_dir}", flush=True)
        for seed in config["seeds"]:
            train_one({**config, "seed": seed}, experiment_dir / f"seed_{seed}", device)
            summary = summarize_experiment(experiment_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Resumen: {experiment_dir / 'summary.json'}", flush=True)


def evaluation_main(model_name, argv=None):
    parser = argparse.ArgumentParser(
        description=f"Evalúa {model_name} en CIFAR test oficial; recupera dataset y bloque del checkpoint.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--experiment-dir", type=Path)
    parser.add_argument("--selection", choices=("best", "last"), default="best",
                        help="Checkpoint por semilla al usar experiment-dir.")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--batch-size", type=positive_int, default=100)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args(argv)
    if args.workers < 0:
        parser.error("workers debe ser >=0.")
    device = resolve_device(args.device)
    if args.checkpoint:
        paths = [args.checkpoint.resolve()]
    else:
        directory = args.experiment_dir.resolve()
        manifest = json.loads((directory / "experiment.json").read_text(encoding="utf-8"))
        paths = [directory / f"seed_{seed}" / f"{args.selection}.pth"
                 for seed in manifest["seeds"]]
    results = []
    for path in paths:
        checkpoint = load_checkpoint(path)
        config = dict(checkpoint["config"])
        if config["model_name"] != model_name:
            parser.error(f"{path} corresponde a {config['model_name']}.")
        config.update(eval_batch_size=args.batch_size, workers=args.workers,
                      download=not args.no_download)
        if args.data_dir:
            config["data_dir"] = str(args.data_dir.expanduser().resolve())
        configure_randomness(config["seed"], config["deterministic"])
        model = build_model(model_name, config["dataset"], config["block_type"],
                            wa_layers=config["wa_layers"], wavelet=config.get("wavelet"),
                            **star_options(config)).to(device)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        loader = get_loader(config, False, device)
        metrics = run_epoch(model, loader, device)
        result = {"checkpoint": str(path), "epoch": checkpoint["epoch"],
                  "dataset": config["dataset"], "block_type": config["block_type"],
                  "model_name": model_name, "wavelet": config.get("wavelet"),
                  "wa_layers": config["wa_layers"],
                  **star_options(config),
                  "seed": config["seed"], **metrics, "environment": environment_info(device)}
        save_json(path.parent / f"evaluation_{path.stem}.json", result)
        results.append(result)
        print(f"{path}: Top-1={metrics['accuracy_pct']:.2f}% loss={metrics['loss']:.4f}")
    if args.experiment_dir:
        values = [row["accuracy_pct"] for row in results]
        summary = {"selection": args.selection, "runs": results,
                   "mean_accuracy_pct": statistics.mean(values),
                   "sample_std_accuracy_pct": statistics.stdev(values) if len(values) > 1 else None}
        save_json(args.experiment_dir / f"evaluation_{args.selection}.json", summary)
        print(json.dumps(summary, indent=2))
