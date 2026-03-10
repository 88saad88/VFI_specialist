"""
Evaluation Script for Video Frame Interpolation

Description:
This script compares an interpolated output video against a ground truth 
high-framerate video (e.g., original30.mp4). For a robust evaluation, it 
calculates metrics frame-by-frame across the entire video.

Metrics Included:
1. PSNR (Peak Signal-to-Noise Ratio): Classic pixel-level difference.
2. SSIM (Structural Similarity Index): Measures perceived change in structural information.
3. LPIPS (Learned Perceptual Image Patch Similarity): (Optional but recommended) 
   A robust deep learning metric that closely mimics human perception.
"""

import argparse
import cv2
import numpy as np
import torch
import warnings

# Suppress warnings from skimage
warnings.filterwarnings("ignore")

try:
    from skimage.metrics import structural_similarity as ssim
    from skimage.metrics import peak_signal_noise_ratio as psnr
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False
    print("Warning: scikit-image not found. Please install with `pip install scikit-image` for PSNR and SSIM.")

try:
    import lpips
    HAS_LPIPS = True
except ImportError:
    HAS_LPIPS = False
    print("Warning: lpips not found. Perceptual metrics will be skipped. Install with `pip install lpips`.")

def evaluate_videos(gt_path, pred_path, device='cuda'):
    """
    Compares two videos frame by frame and returns average evaluation metrics.
    """
    cap_gt = cv2.VideoCapture(gt_path)
    cap_pred = cv2.VideoCapture(pred_path)

    if not cap_gt.isOpened() or not cap_pred.isOpened():
        raise ValueError("Could not open one or both video files.")

    frames_gt = int(cap_gt.get(cv2.CAP_PROP_FRAME_COUNT))
    frames_pred = int(cap_pred.get(cv2.CAP_PROP_FRAME_COUNT))

    if frames_gt != frames_pred:
        print(f"Warning: Frame count mismatch! GT has {frames_gt}, Output has {frames_pred}.")
        print("Will evaluate only up to the shortest length.")

    # Initialize LPIPS model if available
    loss_fn_alex = None
    if HAS_LPIPS:
        loss_fn_alex = lpips.LPIPS(net='alex').to(device)

    total_psnr = 0.0
    total_ssim = 0.0
    total_lpips = 0.0
    frame_count = 0

    print(f"\nEvaluating {pred_path} against {gt_path}...")
    
    while True:
        ret_gt, frame_gt = cap_gt.read()
        ret_pred, frame_pred = cap_pred.read()

        if not ret_gt or not ret_pred:
            break
            
        # Optional: resize if resolutions don't match (for safety)
        if frame_gt.shape != frame_pred.shape:
            frame_pred = cv2.resize(frame_pred, (frame_gt.shape[1], frame_gt.shape[0]))

        # Calculate PSNR and SSIM
        if HAS_SKIMAGE:
            # PSNR
            f_psnr = psnr(frame_gt, frame_pred)
            total_psnr += f_psnr
            
            # SSIM requires grayscale or multi-channel handling
            f_ssim = ssim(frame_gt, frame_pred, channel_axis=2)
            total_ssim += f_ssim

        # Calculate LPIPS
        if HAS_LPIPS and loss_fn_alex is not None:
            # LPIPS expects RGB tensors in range [-1, 1], shape (1, 3, H, W)
            # Convert BGR to RGB
            img_gt_rgb = cv2.cvtColor(frame_gt, cv2.COLOR_BGR2RGB)
            img_pred_rgb = cv2.cvtColor(frame_pred, cv2.COLOR_BGR2RGB)
            
            # Convert to PyTorch tensors and normalize to [-1, 1]
            t_gt = torch.from_numpy(img_gt_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            t_gt = t_gt * 2.0 - 1.0
            
            t_pred = torch.from_numpy(img_pred_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            t_pred = t_pred * 2.0 - 1.0
            
            t_gt = t_gt.to(device)
            t_pred = t_pred.to(device)
            
            with torch.no_grad():
                f_lpips = loss_fn_alex(t_gt, t_pred).item()
                total_lpips += f_lpips

        frame_count += 1
        if frame_count % 10 == 0:
            print(f"Processed {frame_count} frames...")

    cap_gt.release()
    cap_pred.release()

    if frame_count == 0:
        print("No valid frames were processed.")
        return

    print("\n--- Final Evaluation Results ---")
    print(f"Total frames evaluated: {frame_count}")
    
    if HAS_SKIMAGE:
        avg_psnr = total_psnr / frame_count
        avg_ssim = total_ssim / frame_count
        print(f"Average PSNR:  {avg_psnr:.2f} dB  (Higher is better, usually 30+ is good)")
        print(f"Average SSIM:  {avg_ssim:.4f}      (Higher is better, 1.0 is perfect)")
        
    if HAS_LPIPS:
        avg_lpips = total_lpips / frame_count
        print(f"Average LPIPS: {avg_lpips:.4f}      (Lower is better, robust perceptual metric)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Video Frame Interpolation Quality")
    parser.add_argument("--gt", type=str, required=True, help="Path to the original/ground truth video (e.g., original30.mp4)")
    parser.add_argument("--pred", type=str, required=True, help="Path to the generated interpolated video")
    
    args = parser.parse_args()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    evaluate_videos(args.gt, args.pred, device=device)
