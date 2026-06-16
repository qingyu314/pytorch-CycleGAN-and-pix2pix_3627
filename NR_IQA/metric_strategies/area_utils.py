import numpy as np
import scipy.ndimage as ndimage
import torch


def extract_valid_artifact_values(d_out, min_area=5):
    d_flat = d_out.view(-1)
    total_count = d_flat.size(0)

    mask_np = (d_out < 0).cpu().numpy()
    if mask_np.ndim == 4:
        mask_2d = mask_np[0, 0]
    elif mask_np.ndim == 3:
        mask_2d = mask_np[0]
    else:
        mask_2d = mask_np.squeeze()

    labeled_array, num_features = ndimage.label(mask_2d)
    valid_mask_2d = np.zeros_like(mask_2d, dtype=bool)
    for i in range(1, num_features + 1):
        component_mask = labeled_array == i
        if np.sum(component_mask) >= min_area:
            valid_mask_2d |= component_mask

    valid_mask_flat = torch.from_numpy(valid_mask_2d).to(d_out.device).view(-1)
    valid_vals = d_flat[valid_mask_flat]
    return valid_vals, total_count
