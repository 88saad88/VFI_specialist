"""
Main Execution Script for Video Frame Interpolation (Internal Learning)

Description:
This is the main entry point to run the video frame interpolation pipeline. 
It orchestrates the entire workflow:
1. Calls the data loader to split the target video into frames.
2. Initializes the deterministic + CNN hybrid interpolation model.
3. Triggers the internal learning step where the model is trained on the extracted frames.
4. Generates intermediate frames and stitches them back into a high-FPS video.
"""

import os
import glob
import shutil
import argparse
import torch
from torchvision import transforms
from PIL import Image
from data_loader import process_video_to_frames, get_dataloader, frames_to_video
from model import TinyVFINet, train, infer

def main():
    parser = argparse.ArgumentParser(description="Internal Learning for Video Frame Interpolation")
    parser.add_argument("--video", type=str, required=True, help="Path to the target input video")
    parser.add_argument("--output_frames_dir", type=str, default="data/frames", help="Directory to save extracted frames")
    parser.add_argument("--output_interleaved_dir", type=str, default="data/interleaved_frames", help="Directory to save interleaved frames")
    parser.add_argument("--output_video", type=str, default="results/output_interpolated.mp4", help="Path to save the final video")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for internal learning")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for the CNN refiner")
    
    args = parser.parse_args()
    
    # Select compute device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Extract frames from video
    print("\n--- Step 1: Data Preparation ---")
    if not os.path.exists(args.video):
        raise FileNotFoundError(f"Source video not found: {args.video}")
        
    # Clean output directories to ensure a fresh start
    if os.path.exists(args.output_frames_dir):
        shutil.rmtree(args.output_frames_dir)
    if os.path.exists(args.output_interleaved_dir):
        shutil.rmtree(args.output_interleaved_dir)
        
    os.makedirs(args.output_frames_dir, exist_ok=True)
    os.makedirs(args.output_interleaved_dir, exist_ok=True)
        
    num_frames, original_fps = process_video_to_frames(args.video, args.output_frames_dir)
    if num_frames < 3:
        raise ValueError("Video must have at least 3 frames for internal learning supervision.")

    # 2. Setup DataLoader for Triplets
    # Setting num_workers=0 to avoid multiprocessing issues on Windows
    dataloader = get_dataloader(args.output_frames_dir, batch_size=args.batch_size, num_workers=0, shuffle=True)
    
    # 3. Initialize the Hybrid Model
    print("\n--- Step 2: Model Initialization ---")
    model = TinyVFINet().to(device)
    
    # Count parameters to show it's lightweight
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Initialized Flow-Guided Lightweight Refiner with {num_params} trainable parameters.")
    
    # 4. Trigger Internal Learning
    print("\n--- Step 3: Internal Learning Loop ---")
    trained_model = train(
        model=model, 
        dataloader=dataloader, 
        epochs=args.epochs, 
        lr=args.lr, 
        device=device
    )
    
    # 5. Save the adapted model weights
    save_path = os.path.join(os.path.dirname(args.output_frames_dir), "internal_model_weights.pth")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(trained_model.state_dict(), save_path)
    print(f"\nInternal learning finalized. Adapted weights saved to: {save_path}")

    # 6. Inference & Video Generation
    print("\n--- Step 4: Generating High-FPS Video ---")
    transform = transforms.ToTensor()
    to_pil = transforms.ToPILImage()
    
    # We load images alphabetically
    frame_paths = sorted(glob.glob(os.path.join(args.output_frames_dir, "*.png")))
    
    # The output video will have double the framerate
    output_fps = original_fps * 2
    
    # Use the output directory defined in arguments
    interleaved_dir = args.output_interleaved_dir
    os.makedirs(interleaved_dir, exist_ok=True)
    
    print(f"Generating intermediate frames (from {num_frames} frames to {num_frames*2 - 1})...")
    
    for i in range(len(frame_paths) - 1):
        # Original frames t and t+1
        path0 = frame_paths[i]
        path2 = frame_paths[i+1]
        
        img0_pil = Image.open(path0).convert("RGB")
        img2_pil = Image.open(path2).convert("RGB")
        
        img0_tensor = transform(img0_pil).unsqueeze(0)
        img2_tensor = transform(img2_pil).unsqueeze(0)
        
        # Generate intermediate frame t+0.5
        out_tensor = infer(trained_model, img0_tensor, img2_tensor, device)
        out_pil = to_pil(out_tensor.squeeze(0).cpu())
        
        # Save original frame 0
        orig_name_0 = f"frame_{i*2:06d}.png"
        img0_pil.save(os.path.join(interleaved_dir, orig_name_0))
        
        # Save generated intermediate frame 0.5
        inter_name = f"frame_{i*2+1:06d}.png"
        out_pil.save(os.path.join(interleaved_dir, inter_name))
        
    # Don't forget to save the very last original frame
    last_pil = Image.open(frame_paths[-1]).convert("RGB")
    last_name = f"frame_{(len(frame_paths)-1)*2:06d}.png"
    last_pil.save(os.path.join(interleaved_dir, last_name))
    
    print(f"Intermediate frames generated.")
    
    # 7. Reassemble into a video
    frames_to_video(interleaved_dir, args.output_video, output_fps)
    print(f"\nPipeline complete! Output video successfully generated at: {args.output_video}")

if __name__ == "__main__":
    main()
