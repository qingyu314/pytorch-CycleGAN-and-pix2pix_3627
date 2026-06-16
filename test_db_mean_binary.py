"""Binary good/bad test using only CycleGAN D_B feature-map mean.

Dataset convention:
    <dataroot>/<phase>A -> good
    <dataroot>/<phase>B -> bad

Method:
    raw_score = mean(D_B(image))
    mapped_score = (raw_score - min_raw) / (max_raw - min_raw) * 100
    predict good if mapped_score >= 50, otherwise bad.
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
        if "num_batches_tracked" not in key:
            cleaned[key] = value
    return cleaned


def load_discriminator(path, cfg, device):
    net = networks.define_D(
        input_nc=cfg.input_nc,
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


def load_image_tensor(path, transform, device):
    image = Image.open(path).convert("RGB")
    return transform(image).unsqueeze(0).to(device)


@torch.no_grad()
def score_image(path, true_label, netD_B, transform, device):
    image_tensor = load_image_tensor(path, transform, device)
    feature_matrix = netD_B(image_tensor)
    if isinstance(feature_matrix, list):
        feature_matrix = feature_matrix[-1]
    raw_score = feature_matrix.mean().item()
    return {
        "path": str(path),
        "true_label": true_label,
        "raw_D_B_mean": raw_score,
    }


def add_predictions(rows, threshold=50.0):
    raw_scores = [row["raw_D_B_mean"] for row in rows]
    raw_min = min(raw_scores)
    raw_max = max(raw_scores)
    denom = raw_max - raw_min

    for row in rows:
        if abs(denom) < 1e-12:
            mapped_score = 50.0
        else:
            mapped_score = (row["raw_D_B_mean"] - raw_min) / denom * 100.0
        pred_label = "good" if mapped_score >= threshold else "bad"
        row["mapped_score_0_100"] = mapped_score
        row["threshold"] = threshold
        row["pred_label"] = pred_label
        row["correct"] = int(pred_label == row["true_label"])

    return raw_min, raw_max


def summarize(rows):
    total = len(rows)
    correct = sum(row["correct"] for row in rows)

    by_label = {}
    for label in ("good", "bad"):
        tp = sum(row["true_label"] == label and row["pred_label"] == label for row in rows)
        fp = sum(row["true_label"] != label and row["pred_label"] == label for row in rows)
        fn = sum(row["true_label"] == label and row["pred_label"] != label for row in rows)
        support = tp + fn
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / support if support > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        by_label[label] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    accuracy = correct / total if total > 0 else 0.0
    balanced_acc = (by_label["good"]["recall"] + by_label["bad"]["recall"]) / 2
    macro_f1 = (by_label["good"]["f1"] + by_label["bad"]["f1"]) / 2
    return {
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "balanced_acc": balanced_acc,
        "macro_f1": macro_f1,
        "by_label": by_label,
    }


def write_metrics(metrics_path, metrics, raw_min, raw_max):
    by_label = metrics["by_label"]
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value"])
        writer.writerow(["raw_min", raw_min])
        writer.writerow(["raw_max", raw_max])
        writer.writerow(["raw_midpoint_threshold", (raw_min + raw_max) / 2])
        writer.writerow(["accuracy", metrics["accuracy"]])
        writer.writerow(["balanced_acc", metrics["balanced_acc"]])
        writer.writerow(["macro_f1", metrics["macro_f1"]])
        writer.writerow(["recall_good", by_label["good"]["recall"]])
        writer.writerow(["recall_bad", by_label["bad"]["recall"]])
        writer.writerow(["precision_good", by_label["good"]["precision"]])
        writer.writerow(["precision_bad", by_label["bad"]["precision"]])
        writer.writerow(["f1_good", by_label["good"]["f1"]])
        writer.writerow(["f1_bad", by_label["bad"]["f1"]])


def parse_args():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataroot", required=True, help="dataset root with <phase>A=good and <phase>B=bad")
    parser.add_argument("--name", required=True, help="experiment name under checkpoints_dir")
    parser.add_argument("--checkpoints_dir", default="./checkpoints", help="checkpoint root")
    parser.add_argument("--epoch", default="latest", help="checkpoint epoch prefix")
    parser.add_argument("--phase", default="test", help="dataset split prefix, e.g. test -> testA/testB")
    parser.add_argument("--results_dir", default="./results/db_mean_binary", help="where to save CSV")
    parser.add_argument("--device", default=None, help="cuda, cuda:0, or cpu. Defaults to CUDA when available")
    parser.add_argument("--threshold", type=float, default=50.0, help="mapped-score threshold for good")

    parser.add_argument("--input_nc", type=int, default=None, help="D_B input channel count; loaded from train_opt if omitted")
    parser.add_argument("--ndf", type=int, default=None, help="discriminator base filters")
    parser.add_argument("--netD", default=None, help="discriminator type: basic | n_layers | pixel")
    parser.add_argument("--n_layers_D", type=int, default=None, help="layers when netD=n_layers")
    parser.add_argument("--norm", default=None, help="normalization type")
    parser.add_argument("--init_type", default=None, help="kept for define_D compatibility")
    parser.add_argument("--init_gain", type=float, default=None, help="kept for define_D compatibility")
    parser.add_argument("--preprocess", default=None, help="preprocess mode; loaded from train_opt if omitted")
    parser.add_argument("--load_size", type=int, default=None, help="resize size")
    parser.add_argument("--crop_size", type=int, default=None, help="crop size")
    parser.add_argument("--max_dataset_size", type=int, default=None, help="limit images per class")
    return parser.parse_args()


def main():
    args = parse_args()
    saved = read_train_options(args.checkpoints_dir, args.name)

    cfg = argparse.Namespace(
        input_nc=option_value(args, saved, "input_nc", 3),
        ndf=option_value(args, saved, "ndf", 64),
        netD=option_value(args, saved, "netD", "basic"),
        n_layers_D=option_value(args, saved, "n_layers_D", 3),
        norm=option_value(args, saved, "norm", "instance"),
        init_type=option_value(args, saved, "init_type", "normal"),
        init_gain=option_value(args, saved, "init_gain", 0.02),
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
    d_b_path = checkpoint_dir / f"{args.epoch}_net_D_B.pth"
    if not d_b_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {d_b_path}")

    netD_B = load_discriminator(d_b_path, cfg, device)
    transform = get_transform(cfg, grayscale=(cfg.input_nc == 1))

    good_dir = Path(args.dataroot) / f"{args.phase}A"
    bad_dir = Path(args.dataroot) / f"{args.phase}B"
    good_paths = sorted(make_dataset(str(good_dir), cfg.max_dataset_size))
    bad_paths = sorted(make_dataset(str(bad_dir), cfg.max_dataset_size))
    if not good_paths:
        raise RuntimeError(f"No images found in {good_dir}")
    if not bad_paths:
        raise RuntimeError(f"No images found in {bad_dir}")

    rows = []
    for path in good_paths:
        rows.append(score_image(path, "good", netD_B, transform, device))
    for path in bad_paths:
        rows.append(score_image(path, "bad", netD_B, transform, device))

    raw_min, raw_max = add_predictions(rows, threshold=args.threshold)
    metrics = summarize(rows)

    out_dir = Path(args.results_dir) / args.name / f"{args.phase}_{args.epoch}"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "db_mean_binary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    metrics_path = out_dir / "metrics_summary.csv"
    write_metrics(metrics_path, metrics, raw_min, raw_max)

    total = metrics["total"]
    by_label = metrics["by_label"]
    print(f"Saved CSV: {csv_path}")
    print(f"Saved metrics: {metrics_path}")
    print(f"Raw D_B mean min: {raw_min:.6f}")
    print(f"Raw D_B mean max: {raw_max:.6f}")
    print(f"Raw midpoint equivalent to mapped 50: {(raw_min + raw_max) / 2:.6f}")
    print(f"Accuracy: {metrics['correct']}/{total} = {metrics['accuracy']:.4f}")
    print(f"Balanced Acc: {metrics['balanced_acc']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print(f"good recall: {by_label['good']['tp']}/{by_label['good']['support']} = {by_label['good']['recall']:.4f}")
    print(f"bad recall: {by_label['bad']['tp']}/{by_label['bad']['support']} = {by_label['bad']['recall']:.4f}")
    for label, stats in by_label.items():
        print(
            f"{label}: precision {stats['precision']:.4f}, recall {stats['recall']:.4f}, "
            f"f1 {stats['f1']:.4f}"
        )


if __name__ == "__main__":
    main()
