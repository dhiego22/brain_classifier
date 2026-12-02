import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch

class GradCAM3D:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        # Forward and backward hooks
        self.fwd_hook = self.target_layer.register_forward_hook(self._save_activation)
        # Use full backward hook to be robust (PyTorch deprecations)
        self.bwd_hook = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def remove_hooks(self):
        self.fwd_hook.remove()
        self.bwd_hook.remove()

    @torch.enable_grad()
    def __call__(self, x: torch.Tensor, class_idx: int = None):
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logits = self.model(x)  # [1, C]
        probs = torch.softmax(logits, dim=1)

        if class_idx is None:
            class_idx = int(torch.argmax(logits, dim=1).item())

        # Scalar score for the target class
        score = logits[:, class_idx].sum()
        score.backward()

        # weights: GAP over spatial dims of gradients
        grads = self.gradients            # [1, C, d, h, w]
        acts  = self.activations          # [1, C, d, h, w]
        weights = grads.mean(dim=(2, 3, 4), keepdim=True)  # [1, C, 1, 1, 1]

        # Weighted sum of activations
        cam = (weights * acts).sum(dim=1, keepdim=True)    # [1, 1, d, h, w]
        cam = F.relu(cam)

        # Normalize to [0,1]
        cam_min = cam.min()
        cam_max = cam.max()
        if (cam_max - cam_min) > 1e-6:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)

        # Upsample to input spatial size (D, H, W)
        cam_up = F.interpolate(cam, size=x.shape[2:], mode='trilinear', align_corners=False)  # [1,1,D,H,W]
        cam_up = cam_up.squeeze(0).squeeze(0).detach().cpu()  # [D,H,W]

        return cam_up, class_idx, probs.detach().cpu()
        
def save_cam_outputs(cam_3d, ref_nii_path, out_prefix, base_vol=None, alpha=0.35, cmap='jet'):
    cam_np = cam_3d.numpy() if torch.is_tensor(cam_3d) else cam_3d
    ref = nib.load(ref_nii_path)

    # Save NIfTI heatmap aligned to the 3T reference
    cam_img = nib.Nifti1Image(cam_np.astype(np.float32), affine=ref.affine, header=ref.header)
    nib.save(cam_img, out_prefix + '_gradcam.nii.gz')

    # Prepare base volume for overlays
    if base_vol is None:
        base_vol = ref.get_fdata()
    v = base_vol.astype(np.float32)

    # Robust 0-1 normalization for display
    lo, hi = np.percentile(v[np.isfinite(v)], [1, 99])
    v = (v - lo) / (hi - lo + 1e-6)
    v = np.clip(v, 0, 1)

    D, H, W = v.shape
    zc, yc, xc = D // 2, H // 2, W // 2

    # Three orthogonal mid-slices
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    planes = [
        (v[zc, :, :], cam_np[zc, :, :], 'Axial (z mid)'),
        (v[:, yc, :], cam_np[:, yc, :], 'Coronal (y mid)'),
        (v[:, :, xc], cam_np[:, :, xc], 'Sagittal (x mid)'),
    ]
    for k, (img, hm, title) in enumerate(planes):
        ax[k].imshow(img.T, cmap='gray', origin='lower')
        ax[k].imshow(hm.T, cmap=cmap, alpha=alpha, origin='lower')
        ax[k].set_title(title)
        ax[k].axis('off')

    plt.tight_layout()
    plt.savefig(out_prefix + '_overlay.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    plt.savefig(out_prefix + '_overlay.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
