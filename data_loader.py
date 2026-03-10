"""
Data Loader Module for Video Frame Interpolation (Internal Learning)

Description:
This module is responsible for processing the target video, which serves as 
the sole dataset for internal learning. It takes the video file as input, 
splits it into individual consecutive frames, and saves these frames to a 
designated directory. 

These saved frames will subsequently be used to construct the synthetic 
supervision dataset (e.g., taking frames t-1 and t+1 to predict frame t).
"""

import os
import glob
import cv2
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

def process_video_to_frames(video_path, output_dir):
    """
    Extracts frames from the given video and saves them to the output directory as PNG files.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Error opening video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = 0
    print(f"Extracting frames from {video_path} to {output_dir} at {fps} FPS...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Save frame as PNG to preserve quality (lossless)
        frame_filename = os.path.join(output_dir, f"frame_{frame_count:06d}.png")
        cv2.imwrite(frame_filename, frame)
        frame_count += 1

    cap.release()
    print(f"Extraction complete. Total frames saved: {frame_count}")
    return frame_count, fps

class TripletFramesDataset(Dataset):
    """
    Dataset that provides triplets of consecutive frames.
    For internal learning, frames t-1 and t+1 act as inputs to the model, 
    and frame t acts as the target for synthetic supervision.
    """
    def __init__(self, frames_dir, transform=None):
        self.frames_dir = frames_dir
        self.transform = transform
        
        # Find all png frames and sort them alphabetically to maintain video sequence
        self.frame_paths = sorted(glob.glob(os.path.join(frames_dir, "*.png")))
        
        if len(self.frame_paths) < 3:
            raise ValueError("Not enough frames for synthetic supervision. Need at least 3 consecutive frames.")

    def __len__(self):
        # We can form (N - 2) triplets from N consecutive frames
        return len(self.frame_paths) - 2

    def __getitem__(self, idx):
        # Frame t-1
        path0 = self.frame_paths[idx]
        # Frame t (Target)
        path1 = self.frame_paths[idx + 1]
        # Frame t+1
        path2 = self.frame_paths[idx + 2]

        # Load images
        img0 = Image.open(path0).convert("RGB")
        target = Image.open(path1).convert("RGB")
        img2 = Image.open(path2).convert("RGB")

        # Apply transformations (e.g., ToTensor, Normalization)
        if self.transform:
            img0 = self.transform(img0)
            target = self.transform(target)
            img2 = self.transform(img2)

        # Return inputs (frame_t-1, frame_t+1) and ground truth (frame_t)
        return img0, img2, target

def get_dataloader(frames_dir, batch_size=4, num_workers=4, shuffle=True):
    """
    Helper function to create a PyTorch DataLoader for the triplet dataset.
    """
    # Define basic transformations (convert to PyTorch tensors in range [0, 1])
    transform = transforms.Compose([
        transforms.ToTensor()
    ])
    
    dataset = TripletFramesDataset(frames_dir, transform=transform)
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=shuffle, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    return dataloader

def frames_to_video(frames_dir, output_video_path, fps):
    """
    Reads PNG frames from a directory and compiles them into an MP4 video.
    """
    frame_paths = sorted(glob.glob(os.path.join(frames_dir, "*.png")))
    if not frame_paths:
        raise ValueError(f"No PNG frames found in {frames_dir}")
        
    first_frame = cv2.imread(frame_paths[0])
    height, width, layers = first_frame.shape
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, float(fps), (width, height))
    
    print(f"Writing video to {output_video_path} at {fps} FPS...")
    for path in frame_paths:
        frame = cv2.imread(path)
        out.write(frame)
        
    out.release()
    print("Video generation complete.")
