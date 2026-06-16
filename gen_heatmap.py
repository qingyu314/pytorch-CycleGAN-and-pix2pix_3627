import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from NR_IQA.data_factory import DataPreprocessorFactory, center_crop_square
from NR_IQA.model_factory import ModelFactory


def spatial_dcp_heatmap(Ft, Fd, Fr, eps=1e-6, min_energy_quantile=0.30, clamp=True):
    """
    Ft, Fd, Fr: [B, C, H, W]
    return:
        heatmap: [B, 1, H, W]
        energy:  [B, 1, H, W], i.e. ||Fr - Fd||^2 at each location
    """
    U = Fr - Fd
    V = Ft - Fd

    numerator = (V * U).sum(dim=1, keepdim=True)
    energy = (U * U).sum(dim=1, keepdim=True)
    heatmap = numerator / (energy + eps)

    if min_energy_quantile is not None:
        threshold = torch.quantile(energy.flatten(), min_energy_quantile)
        heatmap = torch.where(energy > threshold, heatmap, torch.zeros_like(heatmap))

    if clamp:
        heatmap = torch.clamp(heatmap, 0.0, 1.0)

    return heatmap, energy


def normalize_nonnegative_map(score_map, upper_percentile=99.0, eps=1e-6):
    if upper_percentile is None or upper_percentile <= 0:
        scale = torch.max(score_map)
    else:
        scale = torch.quantile(score_map.flatten(), upper_percentile / 100.0)
    return torch.clamp(score_map / (scale + eps), 0.0, 1.0)


def dt_minus_dr_heatmap(Ft, Fr, polarity="negative", upper_percentile=99.0):
    """
    Direct feature-difference artifact map without a DCP denominator.

    raw_diff = D_t - D_r is saved for analysis.
    For visualization, polarity controls which side is treated as artifact:
        negative: artifact = relu(D_r - D_t), useful when lower D response is more artifact-like
        positive: artifact = relu(D_t - D_r)
        absolute: artifact = abs(D_t - D_r)
    """
    raw_diff = (Ft - Fr).mean(dim=1, keepdim=True)

    if polarity == "negative":
        artifact_score = torch.relu(-raw_diff)
    elif polarity == "positive":
        artifact_score = torch.relu(raw_diff)
    elif polarity == "absolute":
        artifact_score = torch.abs(raw_diff)
    else:
        raise ValueError(f"Unsupported diff polarity: {polarity}")

    heatmap = normalize_nonnegative_map(artifact_score, upper_percentile=upper_percentile)
    return heatmap, raw_diff, artifact_score


def run_discriminator(netD, tensor):
    out = netD(tensor)
    if isinstance(out, list):
        out = out[-1]
    return out


def tensor_to_image_array(image_tensor):
    array = image_tensor.detach().cpu()[0].float().numpy()
    array = (np.transpose(array, (1, 2, 0)) + 1.0) / 2.0
    array = np.clip(array, 0.0, 1.0)
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    return array


def load_display_image(path, size=256):
    image = Image.open(path).convert("RGB")
    image = center_crop_square(image)
    image = image.resize((size, size), Image.BICUBIC)
    return np.asarray(image).astype(np.float32) / 255.0


def save_heatmap_outputs(
    input_path,
    heatmap,
    aux_matrix,
    image_array,
    output_dir,
    alpha=0.45,
    cmap_name="turbo",
    suffix="spatial_dcp",
    aux_suffix="energy",
    colorbar_label="Spatial DCP",
):
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(input_path).stem

    heatmap_np = heatmap.detach().cpu().squeeze().numpy()
    aux_np = aux_matrix.detach().cpu().squeeze().numpy()
    heatmap_up = F.interpolate(
        heatmap.detach().cpu(),
        size=image_array.shape[:2],
        mode="bilinear",
        align_corners=False,
    ).squeeze().numpy()

    np.save(output_dir / f"{stem}_{suffix}.npy", heatmap_np)
    np.save(output_dir / f"{stem}_{aux_suffix}.npy", aux_np)

    cmap = plt.get_cmap(cmap_name)
    heat_rgb = cmap(np.clip(heatmap_up, 0.0, 1.0))[..., :3]
    overlay = np.clip((1.0 - alpha) * image_array + alpha * heat_rgb, 0.0, 1.0)

    Image.fromarray((image_array * 255).astype(np.uint8)).save(output_dir / f"{stem}_input.png")
    Image.fromarray((heat_rgb * 255).astype(np.uint8)).save(output_dir / f"{stem}_heatmap.png")
    Image.fromarray((overlay * 255).astype(np.uint8)).save(output_dir / f"{stem}_overlay.png")

    fig, ax = plt.subplots(figsize=(6, 5), dpi=180)
    im = ax.imshow(heatmap_up, cmap=cmap_name, vmin=0.0, vmax=1.0)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=colorbar_label)
    fig.tight_layout()
    fig.savefig(output_dir / f"{stem}_heatmap_colorbar.png", bbox_inches="tight")
    plt.close(fig)

    return {
        "input": output_dir / f"{stem}_input.png",
        "heatmap": output_dir / f"{stem}_heatmap.png",
        "overlay": output_dir / f"{stem}_overlay.png",
        "heatmap_colorbar": output_dir / f"{stem}_heatmap_colorbar.png",
        "heatmap_npy": output_dir / f"{stem}_{suffix}.npy",
        aux_suffix + "_npy": output_dir / f"{stem}_{aux_suffix}.npy",
    }


def parse_args():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", required=True, help="input image path")
    parser.add_argument("--checkpoints_dir", required=True, help="directory containing *_net_G_A/G_B/D_B.pth")
    parser.add_argument("--epoch", default="latest", help="checkpoint prefix")
    parser.add_argument("--output_dir", default="./results/dcp_heatmap", help="output directory")
    parser.add_argument("--input_nc", type=int, default=1, help="input channel count")
    parser.add_argument("--device", default="cuda:0", help="cuda:0 or cpu")
    parser.add_argument("--mode", choices=["spatial_dcp", "dt_minus_dr"], default="dt_minus_dr", help="heatmap generation mode")
    parser.add_argument("--model_type_A", default="resnet_9blocks", help="G_A architecture")
    parser.add_argument("--model_type_B", default="resnet_9blocks", help="G_B architecture")
    parser.add_argument("--netD", default="basic", help="D_B architecture")
    parser.add_argument("--ndf", type=int, default=64, help="D_B base channels")
    parser.add_argument("--n_layers_D", type=int, default=3, help="D_B layers for n_layers netD")
    parser.add_argument("--min_energy_quantile", type=float, default=0.30, help="mask low-energy positions; set negative to disable")
    parser.add_argument("--diff_polarity", choices=["negative", "positive", "absolute"], default="negative", help="artifact polarity for dt_minus_dr mode")
    parser.add_argument("--diff_upper_percentile", type=float, default=99.0, help="robust display normalization percentile for dt_minus_dr mode")
    parser.add_argument("--alpha", type=float, default=0.45, help="overlay opacity")
    parser.add_argument("--cmap", default="turbo", help="matplotlib colormap")
    parser.add_argument("--no_clamp", action="store_true", help="do not clamp heatmap to [0, 1]")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    checkpoint_dir = Path(args.checkpoints_dir)

    model_GA_path = checkpoint_dir / f"{args.epoch}_net_G_A.pth"
    model_GB_path = checkpoint_dir / f"{args.epoch}_net_G_B.pth"
    model_DB_path = checkpoint_dir / f"{args.epoch}_net_D_B.pth"

    preprocessor = DataPreprocessorFactory.get_preprocessor(args.input_nc)
    img_tensor = DataPreprocessorFactory.load_and_process(args.input, preprocessor).to(device)

    netG_A = ModelFactory.create_G_model(args.model_type_A, str(model_GA_path), str(device), args.input_nc).to(device).eval()
    netG_B = ModelFactory.create_G_model(args.model_type_B, str(model_GB_path), str(device), args.input_nc).to(device).eval()
    netD_B = ModelFactory.create_D_model(args.netD, str(model_DB_path), str(device), args.input_nc, args.ndf, args.n_layers_D).to(device).eval()

    with torch.no_grad():
        fake_B = netG_A(img_tensor)
        fake_A = netG_B(img_tensor)

        Ft = run_discriminator(netD_B, img_tensor)
        Fd = run_discriminator(netD_B, fake_B)
        Fr = run_discriminator(netD_B, fake_A)

        if args.mode == "spatial_dcp":
            min_energy_quantile = None if args.min_energy_quantile < 0 else args.min_energy_quantile
            heatmap, aux_matrix = spatial_dcp_heatmap(
                Ft,
                Fd,
                Fr,
                min_energy_quantile=min_energy_quantile,
                clamp=not args.no_clamp,
            )
            suffix = "spatial_dcp"
            aux_suffix = "energy"
            colorbar_label = "Spatial DCP"
        else:
            heatmap, raw_diff, artifact_score = dt_minus_dr_heatmap(
                Ft,
                Fr,
                polarity=args.diff_polarity,
                upper_percentile=args.diff_upper_percentile,
            )
            aux_matrix = raw_diff
            suffix = f"dt_minus_dr_{args.diff_polarity}_artifact"
            aux_suffix = "raw_dt_minus_dr"
            colorbar_label = "Artifact intensity from D_t - D_r"

    image_array = load_display_image(args.input, size=img_tensor.shape[-1])
    outputs = save_heatmap_outputs(
        args.input,
        heatmap,
        aux_matrix,
        image_array,
        Path(args.output_dir),
        alpha=args.alpha,
        cmap_name=args.cmap,
        suffix=suffix,
        aux_suffix=aux_suffix,
        colorbar_label=colorbar_label,
    )

    print(f"Feature shapes: Ft={tuple(Ft.shape)}, Fd={tuple(Fd.shape)}, Fr={tuple(Fr.shape)}")
    print(f"Mode: {args.mode}")
    print(f"Heatmap range: min={heatmap.min().item():.6f}, max={heatmap.max().item():.6f}, mean={heatmap.mean().item():.6f}")
    if args.mode == "dt_minus_dr":
        print(f"Raw D_t-D_r range: min={raw_diff.min().item():.6f}, max={raw_diff.max().item():.6f}, mean={raw_diff.mean().item():.6f}")
        print(f"Artifact score range: min={artifact_score.min().item():.6f}, max={artifact_score.max().item():.6f}, mean={artifact_score.mean().item():.6f}")
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
