"""Binary A/B-domain test with CycleGAN residuals instead of discriminators.

This follows the residual branch in ``NR_IQA/core_evaluator.py``:
    fake_B = G_A(image)
    fake_A = G_B(image)
    D_deg = mean(abs(image - fake_B))
    D_res = mean(abs(image - fake_A))
    quality_score = D_deg / (D_deg + D_res) * 100

With CycleGAN's usual naming, G_A maps A -> B and G_B maps B -> A.  When
input/output channels match and identity loss was used, an A-domain image should
usually have a smaller residual to G_B(image), while a B-domain image should
usually have a smaller residual to G_A(image).  The default threshold is 50:
    predict A if quality_score >= 50, otherwise B.
"""

import argparse
import csv
from pathlib import Path

import torch

from data.image_folder import make_dataset
from models import networks
from NR_IQA.data_factory import DataPreprocessorFactory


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


def define_generator(model_type, input_nc, cfg):
    if model_type == "resnet_9blocks":
        return networks.define_G(
            input_nc,
            input_nc,
            cfg.ngf,
            "resnet_9blocks",
            cfg.norm,
            use_dropout=False,
            init_type=cfg.init_type,
            init_gain=cfg.init_gain,
        )
    if model_type == "resnet_6blocks":
        return networks.define_G(
            input_nc,
            input_nc,
            cfg.ngf,
            "resnet_6blocks",
            cfg.norm,
            use_dropout=False,
            init_type=cfg.init_type,
            init_gain=cfg.init_gain,
        )
    if model_type == "speckle_physical":
        return networks.SpecklePhysicalGenerator(kernel_size=31)
    raise ValueError(f"Unsupported generator type: {model_type}")


def load_generator(path, model_type, input_nc, cfg, device):
    net = define_generator(model_type, input_nc, cfg)
    state_dict = load_state_dict(path, device)
    missing, unexpected = net.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"Warning: missing keys when loading {path}: {missing}")
    if unexpected:
        print(f"Warning: unexpected keys when loading {path}: {unexpected}")
    net.to(device)
    net.eval()
    return net


@torch.no_grad()
def evaluate_image(path, true_label, netG_A, netG_B, preprocessor, threshold, device):
    image_tensor = DataPreprocessorFactory.load_and_process(str(path), preprocessor).to(device)
    fake_B_tensor = netG_A(image_tensor)
    fake_A_tensor = netG_B(image_tensor)

    d_deg = torch.mean(torch.abs(image_tensor - fake_B_tensor)).item()
    d_res = torch.mean(torch.abs(image_tensor - fake_A_tensor)).item()
    quality_score = d_deg / (d_deg + d_res + 1e-8) * 100.0

    pred_label = "A" if quality_score >= threshold else "B"
    return {
        "path": str(path),
        "true_label": true_label,
        "pred_label": pred_label,
        "correct": int(pred_label == true_label),
        "quality_score": quality_score,
        "threshold": threshold,
        "D_deg_L1_to_G_A": d_deg,
        "D_res_L1_to_G_B": d_res,
        "residual_margin_Ddeg_minus_Dres": d_deg - d_res,
    }


def summarize(rows):
    total = len(rows)
    correct = sum(row["correct"] for row in rows)

    by_label = {}
    for label in ("A", "B"):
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
    balanced_acc = (by_label["A"]["recall"] + by_label["B"]["recall"]) / 2
    macro_f1 = (by_label["A"]["f1"] + by_label["B"]["f1"]) / 2
    return {
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "balanced_acc": balanced_acc,
        "macro_f1": macro_f1,
        "by_label": by_label,
    }


def parse_args():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataroot", required=True, help="dataset root with <phase>A and <phase>B folders")
    parser.add_argument("--name", required=True, help="experiment name under checkpoints_dir")
    parser.add_argument("--checkpoints_dir", default="./checkpoints", help="checkpoint root")
    parser.add_argument("--epoch", default="latest", help="checkpoint epoch prefix")
    parser.add_argument("--phase", default="test", help="dataset split prefix, e.g. test -> testA/testB")
    parser.add_argument("--results_dir", default="./results/residual_binary", help="where to save CSV")
    parser.add_argument("--device", default=None, help="cuda, cuda:0, or cpu. Defaults to CUDA when available")
    parser.add_argument("--threshold", type=float, default=50.0, help="A-domain threshold for residual quality score")

    parser.add_argument("--input_nc", type=int, default=None, help="channel count; loaded from train_opt if omitted")
    parser.add_argument("--output_nc", type=int, default=None, help="must match input_nc for residual classification")
    parser.add_argument("--ngf", type=int, default=None, help="generator base filters")
    parser.add_argument("--norm", default=None, help="normalization type")
    parser.add_argument("--init_type", default=None, help="kept for define_G compatibility")
    parser.add_argument("--init_gain", type=float, default=None, help="kept for define_G compatibility")
    parser.add_argument("--model_type_A", default="resnet_9blocks", help="G_A architecture")
    parser.add_argument("--model_type_B", default="resnet_9blocks", help="G_B architecture")
    parser.add_argument("--max_dataset_size", type=int, default=None, help="limit images per domain")
    return parser.parse_args()


def write_metrics(metrics_path, metrics):
    by_label = metrics["by_label"]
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


def main():
    args = parse_args()
    saved = read_train_options(args.checkpoints_dir, args.name)

    cfg = argparse.Namespace(
        input_nc=option_value(args, saved, "input_nc", 3),
        output_nc=option_value(args, saved, "output_nc", 3),
        ngf=option_value(args, saved, "ngf", 64),
        norm=option_value(args, saved, "norm", "instance"),
        init_type=option_value(args, saved, "init_type", "normal"),
        init_gain=option_value(args, saved, "init_gain", 0.02),
        max_dataset_size=option_value(args, saved, "max_dataset_size", float("inf")),
    )

    if cfg.input_nc != cfg.output_nc:
        raise ValueError(
            "Residual binary classification requires input_nc == output_nc, "
            f"but got input_nc={cfg.input_nc}, output_nc={cfg.output_nc}."
        )
    if args.max_dataset_size is not None:
        cfg.max_dataset_size = args.max_dataset_size

    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    checkpoint_dir = Path(args.checkpoints_dir) / args.name
    g_a_path = checkpoint_dir / f"{args.epoch}_net_G_A.pth"
    g_b_path = checkpoint_dir / f"{args.epoch}_net_G_B.pth"
    if not g_a_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {g_a_path}")
    if not g_b_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {g_b_path}")

    netG_A = load_generator(g_a_path, args.model_type_A, cfg.input_nc, cfg, device)
    netG_B = load_generator(g_b_path, args.model_type_B, cfg.input_nc, cfg, device)
    preprocessor = DataPreprocessorFactory.get_preprocessor(cfg.input_nc)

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
        rows.append(evaluate_image(path, "A", netG_A, netG_B, preprocessor, args.threshold, device))
    for path in paths_B:
        rows.append(evaluate_image(path, "B", netG_A, netG_B, preprocessor, args.threshold, device))

    out_dir = Path(args.results_dir) / args.name / f"{args.phase}_{args.epoch}"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "residual_binary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    metrics = summarize(rows)
    metrics_path = out_dir / "metrics_summary.csv"
    write_metrics(metrics_path, metrics)

    total = metrics["total"]
    by_label = metrics["by_label"]
    print(f"Saved CSV: {csv_path}")
    print(f"Saved metrics: {metrics_path}")
    print(f"Accuracy: {metrics['correct']}/{total} = {metrics['accuracy']:.4f}")
    print(f"Balanced Acc: {metrics['balanced_acc']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print(f"A recall: {by_label['A']['tp']}/{by_label['A']['support']} = {by_label['A']['recall']:.4f}")
    print(f"B recall: {by_label['B']['tp']}/{by_label['B']['support']} = {by_label['B']['recall']:.4f}")
    for label, stats in by_label.items():
        print(
            f"{label}: precision {stats['precision']:.4f}, recall {stats['recall']:.4f}, "
            f"f1 {stats['f1']:.4f}"
        )


if __name__ == "__main__":
    main()
