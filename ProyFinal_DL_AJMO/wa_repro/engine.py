"""Entrenamiento, evaluación, checkpoints y resumen de corridas CIFAR."""

import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import time

import numpy as np
import torch
from torch.nn import functional as F
import torchvision

from .data import get_loader
from .models import build_model, star_options, uses_wa

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((PROJECT_ROOT / "protocol.json").read_text(encoding="utf-8"))


def save_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_checkpoint(path, checkpoint):
    temporary = path.with_name(path.name + ".tmp")
    # Guardar no cambia el device del modelo vivo ni del optimizador.
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def source_hashes():
    """Registra solo código y configuración; excluye datos, resultados y entornos."""
    paths = [PROJECT_ROOT / "protocol.json", PROJECT_ROOT / "requirements.txt"]
    for folder in ("wa_repro", "Wavelet", "VGG16bn", "VGG16bn-WA_Star"):
        paths.extend(p for p in (PROJECT_ROOT / folder).rglob("*")
                     if p.suffix in {".py", ".json"})
    return {p.relative_to(PROJECT_ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)}


def environment_info(device):
    return {"python": platform.python_version(), "platform": platform.platform(),
            "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
            "numpy": np.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}


def configure_randomness(seed, deterministic=False):
    # Necesario para kernels cuBLAS deterministas si se solicita esa opción.
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def capture_rng(generators):
    np_state = np.random.get_state()
    return {"python": random.getstate(),
            "numpy": [np_state[0], np_state[1].tolist(), *np_state[2:]],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "loaders": {key: gen.get_state() for key, gen in generators.items()}}


def restore_rng(state, generators):
    random.setstate(state["python"])
    np_state = state["numpy"]
    np.random.set_state((np_state[0], np.array(np_state[1], dtype=np.uint32),
                         *np_state[2:]))
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    for key, generator in generators.items():
        generator.set_state(state["loaders"][key])


def learning_rate(epoch_index, config):
    """epoch_index inicia en 0, como adjust_learning_rate en upstream."""
    if config["lr_schedule"] == "repo":
        exponent = int(epoch_index > 80) + int(epoch_index > 120)
    elif config["lr_schedule"] == "paper":
        exponent = int(epoch_index >= 80) + int(epoch_index >= 120)
    else:
        raise ValueError("Calendario desconocido.")
    return config["learning_rate"] * 0.1**exponent


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    samples, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Se encontró una pérdida no finita.")
            if training:
                loss.backward()
                optimizer.step()
            count = labels.numel()
            samples += count
            correct += (logits.detach().argmax(1) == labels).sum().item()
            loss_sum += loss.item() * count
    if samples == 0:
        raise ValueError("El loader está vacío.")
    return {"samples": samples, "correct": correct,
            "loss": loss_sum / samples, "accuracy_pct": 100.0 * correct / samples}


def write_history(path, history):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    temporary.replace(path)


def log_message(directory, message):
    print(message, flush=True)
    with (directory / "train.log").open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def train_one(config, directory, device, checkpoint=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=checkpoint is not None)
    configure_randomness(config["seed"], config["deterministic"])
    generators = {key: torch.Generator().manual_seed(config["seed"] + offset)
                  for offset, key in enumerate(("train", "test"))}
    train_loader = get_loader(config, True, device, generators["train"])
    test_loader = get_loader(config, False, device, generators["test"])
    model = build_model(config["model_name"], config["dataset"], config["block_type"],
                        wa_layers=config["wa_layers"], wavelet=config.get("wavelet"),
                        **star_options(config)).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=config["learning_rate"],
                                momentum=config["momentum"],
                                weight_decay=config["weight_decay"])
    history, best_accuracy, best_epoch = [], -1.0, 0
    if checkpoint is not None:
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        history = checkpoint["history"]
        best_accuracy, best_epoch = checkpoint["best_accuracy_pct"], checkpoint["best_epoch"]
        restore_rng(checkpoint["rng"], generators)
        # Si se interrumpió entre guardar best y last, recuperar best desde last.
        if checkpoint["epoch"] == best_epoch:
            save_checkpoint(directory / "best.pth", checkpoint)
        log_message(directory, f"Reanudando después de la época {checkpoint['epoch']}.")
    else:
        save_json(directory / "config.json", {
            **config, "protocol": PROTOCOL, "source_sha256": source_hashes(),
            "environment": environment_info(device),
            "num_parameters": sum(p.numel() for p in model.parameters()),
            "train_samples": len(train_loader.dataset), "test_samples": len(test_loader.dataset),
        })
        (directory / "structure.txt").write_text(str(model) + "\n", encoding="utf-8")
    log_message(directory, f"{config['model_name']} {config['dataset']} "
                f"{config['block_type']} seed={config['seed']} device={device}")
    if uses_wa(config["model_name"]):
        log_message(directory, f"WA wavelet={config['wavelet']} layers={config['wa_layers']}")
    if star_options(config):
        log_message(directory, f"StarOp {star_options(config)}")
    for epoch_index in range(len(history), config["epochs"]):
        started = time.perf_counter()
        lr = learning_rate(epoch_index, config)
        for group in optimizer.param_groups:
            group["lr"] = lr
        training = run_epoch(model, train_loader, device, optimizer)
        testing = run_epoch(model, test_loader, device)
        epoch = epoch_index + 1
        improved = testing["accuracy_pct"] > best_accuracy
        if improved:
            best_accuracy, best_epoch = testing["accuracy_pct"], epoch
        history.append({"epoch": epoch, "epoch_index": epoch_index, "learning_rate": lr,
                        "train_loss": training["loss"],
                        "train_accuracy_pct": training["accuracy_pct"],
                        "test_loss": testing["loss"],
                        "test_accuracy_pct": testing["accuracy_pct"],
                        "seconds": time.perf_counter() - started})
        state = {"format_version": 1, "config": config, "epoch": epoch,
                 "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "best_accuracy_pct": best_accuracy, "best_epoch": best_epoch,
                 "history": history, "rng": capture_rng(generators)}
        # last permite retomar desde la última época completa sin mover el modelo.
        save_checkpoint(directory / "last.pth", state)
        if improved:
            save_checkpoint(directory / "best.pth", state)
        write_history(directory / "history.csv", history)
        log_message(directory, f"Epoch {epoch:03d}/{config['epochs']} lr={lr:.6g} "
                    f"train loss={training['loss']:.4f} acc={training['accuracy_pct']:.2f}% "
                    f"test loss={testing['loss']:.4f} acc={testing['accuracy_pct']:.2f}% "
                    f"best={best_accuracy:.2f}%")
    result = {"model_name": config["model_name"], "dataset": config["dataset"],
              "block_type": config["block_type"], "seed": config["seed"],
              "wavelet": config.get("wavelet"), "wa_layers": config["wa_layers"],
              **star_options(config),
              "epochs_completed": len(history), "epochs_requested": config["epochs"],
              "completed": len(history) == config["epochs"],
              "best_epoch": best_epoch, "best_accuracy_pct": best_accuracy,
              "final_accuracy_pct": history[-1]["test_accuracy_pct"],
              "seconds": sum(row["seconds"] for row in history)}
    write_history(directory / "history.csv", history)
    save_json(directory / "metrics.json", result)
    return result


def summarize_experiment(directory):
    manifest = json.loads((directory / "experiment.json").read_text(encoding="utf-8"))
    runs = []
    for seed in manifest["seeds"]:
        path = directory / f"seed_{seed}" / "metrics.json"
        if path.exists():
            result = json.loads(path.read_text(encoding="utf-8"))
            if result["completed"]:
                runs.append(result)
    summary = {"requested_seeds": manifest["seeds"], "completed_runs": len(runs),
               "all_completed": len(runs) == len(manifest["seeds"]), "runs": runs}
    for metric in ("best_accuracy_pct", "final_accuracy_pct"):
        values = [run[metric] for run in runs]
        summary[metric] = {"mean": statistics.mean(values) if values else None,
                           "sample_std": statistics.stdev(values) if len(values) > 1 else None}
    config = manifest["config"]
    summary["model_name"] = config["model_name"]
    summary["dataset"] = config["dataset"]
    summary["block_type"] = config["block_type"]
    summary["wavelet"] = config.get("wavelet")
    summary["wa_layers"] = config["wa_layers"]
    summary.update(star_options(config))
    summary["variant"] = ("baseline" if not uses_wa(config["model_name"]) else
                          "wa_star" if any(star_options(config).values()) else "wa_normal")
    save_json(directory / "summary.json", summary)
    return summary
