import os
from gradcam import GradCAM3D, save_cam_outputs
import torch

def explain(model, val_loader):
    os.makedirs('gradcam', exist_ok=True)
    dir_out = "gradcam"
    for filename in os.listdir(dir_out):
        filepath = os.path.join(dir_out, filename)
        if os.path.isfile(filepath):
            os.remove(filepath)
    
    # Target the last conv block before pooling to retain more spatial detail
    cam_extractor = GradCAM3D(model, target_layer=model.conv3)
    
    class_names = ['HC', 'PPTH', 'APTH', 'MCM']

    directory = "/data/amciilab/dhiego/headache_dataset_2026/"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model.eval()
    # Ensure gradients are allowed (do NOT wrap with torch.no_grad())
    for x, mask, y, name in val_loader:
    
        x = x.to(device)
        # Expecting batch_size=1 for clearer filenames; if not, loop batch elements
        cam_3d, pred_idx, probs = cam_extractor(x)
        pred_cls = class_names[int(pred_idx)]
        pred_prob = float(probs[0, int(pred_idx)])
    
        f3 = name[0] if isinstance(name, (list, tuple)) else str(name)
        case_id = os.path.splitext(os.path.basename(f3))[0]
    
        out_prefix = os.path.join('gradcam', f'{case_id}_pred-{pred_cls}_{pred_prob:.3f}')
    
        # Use the 3T NIfTI for affine/header to save the CAM volume aligned to the brain
        ref_nii_path = os.path.join(directory, f3)
    
        # Overlay on 3T volume for intuition (you can pass the 7T instead if preferred)
        save_cam_outputs(
            cam_3d,
            ref_nii_path=ref_nii_path,
            out_prefix=out_prefix,
            base_vol=x.squeeze().detach().cpu().numpy(),
            alpha=0.35,
            cmap='jet'
        )
    # If you’re done with CAMs, free hooks
    cam_extractor.remove_hooks()
