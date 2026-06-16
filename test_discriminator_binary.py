"""Binary test CycleGAN discriminators on real images only.

This script does not run generators and does not create fake images.  It loads
CycleGAN's two discriminators and reuses the LSGAN loss to classify images from
``<dataroot>/<phase>A`` and ``<dataroot>/<phase>B``.

For CycleGAN naming:
    D_A judges domain B realness.
    D_B judges domain A realness.

The default prediction compares LSGAN real-label loss:
    predict A if loss_real(D_B, image) <= loss_real(D_A, image), else B.
"""

import argparse
import csv
from pathlib import Path

import torch
from PIL import Image

from data.base_dataset import get_transform
from data.image_folder import make_dataset
from models import networks


def _coerce_value(value):
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered == "none":
        return None
    if lowered == "inf":
        return float("inf")
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def read_train_options(checkpoints_dir, name):
    opt_path = Path(checkpoints_dir) / name / "train_opt.txt"
    if not opt_path.exists():
        return {}

    options = {}
    for line in opt_path.read_text(encoding="utf-8").splitlines():
        if ":" not in line or line.startswith("-"):
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.split("[default:", 1)[0].strip()
        if key and value:
            options[key] = _coerce_value(value)
    return options


def option_value(args, saved_options, name, fallback):
    value = getattr(args, name)
    if value is not None:
        return value
    return saved_options.get(name, fallback)


def load_state_dict(path, device):
    try:
        state_dict = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(path, map_location=device)

    cleaned = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        if key.startswith("_orig_mod."):
            key = key[len("_orig_mod.") :]
        cleaned[key] = value
    return cleaned


def load_discriminator(path, input_nc, cfg, device):
    net = networks.define_D(
        input_nc=input_nc,
        ndf=cfg.ndf,
        netD=cfg.netD,
        n_layers_D=cfg.n_layers_D,
        norm=cfg.norm,
        init_type=cfg.init_type,
        init_gain=cfg.init_gain,
    )
    net.load_state_dict(load_state_dict(path, device))
    net.to(device)
    net.eval()
    return net


def build_image_transform(cfg, input_nc):
    return get_transform(cfg, grayscale=(input_nc == 1))


def load_image_tensor(path, transform, device):
    image = Image.open(path).convert("RGB")
    return transform(image).unsqueeze(0).to(device)


@torch.no_grad()
def discriminator_metrics(netD, criterion, image_tensor):
    prediction = netD(image_tensor)
    real_loss = criterion(prediction, True).item()
    fake_loss = criterion(prediction, False).item()
    mean_score = prediction.mean().item()
    return real_loss, fake_loss, mean_score


def evaluate_image(path, true_label, netD_A, netD_B, criterion, transform_A, transform_B, device):
    image_for_D_B = load_image_tensor(path, transform_A, device)
    image_for_D_A = load_image_tensor(path, transform_B, device)

    d_a_real_loss, d_a_fake_loss, d_a_mean = discriminator_metrics(netD_A, criterion, image_for_D_A)
    d_b_real_loss, d_b_fake_loss, d_b_mean = discriminator_metrics(netD_B, criterion, image_for_D_B)

    pred_label = "A" if d_b_real_loss <= d_a_real_loss else "B"
    expected_real_loss = d_b_real_loss if true_label == "A" else d_a_real_loss
    expected_fake_loss = d_b_fake_loss if true_label == "A" else d_a_fake_loss
    expected_real_pred = expected_real_loss <= expected_fake_loss

    return {
        "path": str(path),
        "true_label": true_label,
        "pred_label": pred_label,
        "correct": int(pred_label == true_label),
        "D_A_real_loss": d_a_real_loss,
        "D_A_fake_loss": d_a_fake_loss,
        "D_A_mean": d_a_mean,
        "D_B_real_loss": d_b_real_loss,
        "D_B_fake_loss": d_b_fake_loss,
        "D_B_mean": d_b_mean,
        "expected_discriminator_real_pred": int(expected_real_pred),
    }


def summarize(rows):
    total = len(rows)
    correct = sum(row["correct"] for row in rows)
    real_accept = sum(row["expected_discriminator_real_pred"] for row in rows)

    by_label = {}
    for label in ("A", "B"):
        tp = sum(row["true_label"] == label and row["pred_label"] == label for row in rows)
        fp = sum(row["true_label"] != label and row["pred_label"] == label for row in rows)
        fn = sum(row["true_label"] == label and row["pred_label"] != label for row in rows)
        support = tp + fn
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / support if support > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        real_accept_label = sum(
            row["true_label"] == label and row["expected_discriminator_real_pred"] for row in rows
        )
        by_label[label] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "real_accept": real_accept_label,
        }

    accuracy = correct / total if total > 0 else 0.0
    balanced_acc = (by_label["A"]["recall"] + by_label["B"]["recall"]) / 2
    macro_f1 = (by_label["A"]["f1"] + by_label["B"]["f1"]) / 2
    return {
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "balanced_acc": balanced_acc,
        "macro_f1": macro_f1,
        "real_accept": real_accept,
        "by_label": by_label,
    }


def parse_args():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataroot", required=True, help="dataset root with <phase>A and <phase>B folders")
    parser.add_argument("--name", required=True, help="experiment name under checkpoints_dir")
    parser.add_argument("--checkpoints_dir", default="./checkpoints", help="checkpoint root")
    parser.add_argument("--epoch", default="latest", help="checkpoint epoch prefix")
    parser.add_argument("--phase", default="test", help="dataset split prefix, e.g. test -> testA/testB")
    parser.add_argument("--results_dir", default="./results/discriminator_binary", help="where to save CSV")
    parser.add_argument("--device", default=None, help="cuda, cuda:0, or cpu. Defaults to CUDA when available")

    parser.add_argument("--input_nc", type=int, default=None, help="A-domain channel count; loaded from train_opt if omitted")
    parser.add_argument("--output_nc", type=int, default=None, help="B-domain channel count; loaded from train_opt if omitted")
    parser.add_argument("--ndf", type=int, default=None, help="discriminator base filters")
    parser.add_argument("--netD", default=None, help="discriminator type: basic | n_layers | pixel")
    parser.add_argument("--n_layers_D", type=int, default=None, help="layers when netD=n_layers")
    parser.add_argument("--norm", default=None, help="normalization type")
    parser.add_argument("--init_type", default=None, help="kept for define_D compatibility")
    parser.add_argument("--init_gain", type=float, default=None, help="kept for define_D compatibility")
    parser.add_argument("--gan_mode", default=None, help="GAN loss mode; use lsgan for CycleGAN default")

    parser.add_argument("--preprocess", default=None, help="preprocess mode; loaded from train_opt if omitted")
    parser.add_argument("--load_size", type=int, default=None, help="resize size")
    parser.add_argument("--crop_size", type=int, default=None, help="crop size")
    parser.add_argument("--max_dataset_size", type=int, default=None, help="limit images per domain")
    return parser.parse_args()


def main():
    args = parse_args()
    saved = read_train_options(args.checkpoints_dir, args.name)

    cfg = argparse.Namespace(
        input_nc=option_value(args, saved, "input_nc", 3),
        output_nc=option_value(args, saved, "output_nc", 3),
        ndf=option_value(args, saved, "ndf", 64),
        netD=option_value(args, saved, "netD", "basic"),
        n_layers_D=option_value(args, saved, "n_layers_D", 3),
        norm=option_value(args, saved, "norm", "instance"),
        init_type=option_value(args, saved, "init_type", "normal"),
        init_gain=option_value(args, saved, "init_gain", 0.02),
        gan_mode=option_value(args, saved, "gan_mode", "lsgan"),
        preprocess=option_value(args, saved, "preprocess", "resize"),
        load_size=option_value(args, saved, "load_size", 256),
        crop_size=option_value(args, saved, "crop_size", 256),
        max_dataset_size=option_value(args, saved, "max_dataset_size", float("inf")),
        no_flip=True,
    )

    if args.max_dataset_size is not None:
        cfg.max_dataset_size = args.max_dataset_size

    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    checkpoint_dir = Path(args.checkpoints_dir) / args.name
    d_a_path = checkpoint_dir / f"{args.epoch}_net_D_A.pth"
    d_b_path = checkpoint_dir / f"{args.epoch}_net_D_B.pth"
    if not d_a_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {d_a_path}")
    if not d_b_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {d_b_path}")

    netD_A = load_discriminator(d_a_path, cfg.output_nc, cfg, device)
    netD_B = load_discriminator(d_b_path, cfg.input_nc, cfg, device)
    criterion = networks.GANLoss(cfg.gan_mode).to(device)

    transform_A = build_image_transform(cfg, cfg.input_nc)
    transform_B = build_image_transform(cfg, cfg.output_nc)

    dir_A = Path(args.dataroot) / f"{args.phase}A"
    dir_B = Path(args.dataroot) / f"{args.phase}B"
    paths_A = sorted(make_dataset(str(dir_A), cfg.max_dataset_size))
    paths_B = sorted(make_dataset(str(dir_B), cfg.max_dataset_size))
    if not paths_A:
        raise RuntimeError(f"No images found in {dir_A}")
    if not paths_B:
        raise RuntimeError(f"No images found in {dir_B}")

    rows = []
    for path in paths_A:
        rows.append(evaluate_image(path, "A", netD_A, netD_B, criterion, transform_A, transform_B, device))
    for path in paths_B:
        rows.append(evaluate_image(path, "B", netD_A, netD_B, criterion, transform_A, transform_B, device))

    out_dir = Path(args.results_dir) / args.name / f"{args.phase}_{args.epoch}"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "discriminator_binary.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    metrics = summarize(rows)
    total = metrics["total"]
    by_label = metrics["by_label"]

    metrics_path = out_dir / "metrics_summary.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value"])
        writer.writerow(["accuracy", metrics["accuracy"]])
        writer.writerow(["balanced_acc", metrics["balanced_acc"]])
        writer.writerow(["macro_f1", metrics["macro_f1"]])
        writer.writerow(["recall_A", by_label["A"]["recall"]])
        writer.writerow(["recall_B", by_label["B"]["recall"]])
        writer.writerow(["precision_A", by_label["A"]["precision"]])
        writer.writerow(["precision_B", by_label["B"]["precision"]])
        writer.writerow(["f1_A", by_label["A"]["f1"]])
        writer.writerow(["f1_B", by_label["B"]["f1"]])
        writer.writerow(["real_accept", metrics["real_accept"] / total if total > 0 else 0.0])

    print(f"Saved CSV: {csv_path}")
    print(f"Saved metrics: {metrics_path}")
    print(f"Accuracy: {metrics['correct']}/{total} = {metrics['accuracy']:.4f}")
    print(f"Balanced Acc: {metrics['balanced_acc']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print(f"A recall: {by_label['A']['tp']}/{by_label['A']['support']} = {by_label['A']['recall']:.4f}")
    print(f"B recall: {by_label['B']['tp']}/{by_label['B']['support']} = {by_label['B']['recall']:.4f}")
    print(f"Expected-domain real acceptance: {metrics['real_accept']}/{total} = {metrics['real_accept'] / total:.4f}")
    for label, stats in by_label.items():
        print(
            f"{label}: precision {stats['precision']:.4f}, recall {stats['recall']:.4f}, "
            f"f1 {stats['f1']:.4f}, real_accept {stats['real_accept']}/{stats['support']}"
        )


if __name__ == "__main__":
    main()
