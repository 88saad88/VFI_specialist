"""
Model and Training Module for Video Frame Interpolation (Internal Learning)

Description:
This module contains the "Flow-Guided Lightweight Refiner". 
It operates in two steps:
1. Deterministic Step: Uses OpenCV's Dense Optical Flow to calculate motion 
   between frames and warps them toward the target intermediate frame.
2. Deep Network Step: A tiny CNN takes the warped 'draft' frames and original 
   frames, predicting a blending mask and a residual correction to produce 
   a sharp, artifact-free output.

The lightweight nature of the CNN allows for very fast internal learning 
directly on the target video's frames.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import cv2
import numpy as np

def compute_optical_flow(img1_tensor, img2_tensor):
    """
    Computes dense optical flow from img1 to img2 for a batch of tensors.
    Uses OpenCV's Farneback algorithm.
    img1_tensor, img2_tensor: (B, C, H, W) in range [0, 1]
    Returns: flow tensor of shape (B, 2, H, W)
    """
    B, C, H, W = img1_tensor.shape
    flows = []
    
    for i in range(B):
        # Convert to numpy, uint8, and grayscale for OpenCV
        im1 = (img1_tensor[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        im2 = (img2_tensor[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        
        gray1 = cv2.cvtColor(im1, cv2.COLOR_RGB2GRAY)
        gray2 = cv2.cvtColor(im2, cv2.COLOR_RGB2GRAY)
        
        # Calculate Optical Flow (Farneback)
        flow = cv2.calcOpticalFlowFarneback(
            gray1, gray2, None, 
            pyr_scale=0.5, levels=3, winsize=15, 
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        
        # Convert back to PyTorch tensor, shape (2, H, W)
        flow_tensor = torch.from_numpy(flow).permute(2, 0, 1).float()
        flows.append(flow_tensor)
        
    return torch.stack(flows).to(img1_tensor.device)

def warp(img, flow):
    """
    Warps an image using the provided optical flow.
    img: (B, C, H, W)
    flow: (B, 2, H, W) - Flow vectors in pixels
    """
    B, C, H, W = img.size()
    
    # Create a meshgrid of normalized coordinates
    xx = torch.arange(0, W).view(1, -1).repeat(H, 1)
    yy = torch.arange(0, H).view(-1, 1).repeat(1, W)
    xx = xx.view(1, 1, H, W).repeat(B, 1, 1, 1)
    yy = yy.view(1, 1, H, W).repeat(B, 1, 1, 1)
    grid = torch.cat((xx, yy), 1).float().to(img.device)
    
    # Add flow to the grid
    vgrid = grid + flow
    
    # Normalize grid to [-1, 1] for grid_sample
    vgrid[:, 0, :, :] = 2.0 * vgrid[:, 0, :, :] / max(W - 1, 1) - 1.0
    vgrid[:, 1, :, :] = 2.0 * vgrid[:, 1, :, :] / max(H - 1, 1) - 1.0
    
    vgrid = vgrid.permute(0, 2, 3, 1) # (B, H, W, 2)
    
    # Warp image based on the grid
    output = F.grid_sample(img, vgrid, padding_mode='border', align_corners=True)
    return output

class TinyVFINet(nn.Module):
    def __init__(self):
        super(TinyVFINet, self).__init__()
        # Input: img0, img2, warped_img0, warped_img2 (3*4 = 12 channels)
        # Output: mask (1 channel) + residual (3 channels) = 4 channels
        self.conv1 = nn.Conv2d(12, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 4, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, img0, img2, warped_img0, warped_img2):
        # Concatenate all inputs along the channel dimension
        x = torch.cat([img0, img2, warped_img0, warped_img2], dim=1)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        out = self.conv3(x)
        
        # Blending mask for the warped images [0, 1] range
        mask = self.sigmoid(out[:, 0:1, :, :])
        
        # Residual image to fix artifacts (unbounded, can be negative)
        residual = out[:, 1:4, :, :]
        
        # Blend the two warped drafts using the learned mask
        blended = mask * warped_img0 + (1 - mask) * warped_img2
        
        # Add the learned residual correction
        final_output = blended + residual
        
        # Clamp to valid image range [0, 1]
        return torch.clamp(final_output, 0.0, 1.0)

def build_model():
    """
    Constructs and returns the neural network architecture.
    """
    return TinyVFINet()

def train(model, dataloader, epochs=5, lr=1e-3, device='cpu'):
    """
    Executes the internal learning loop using synthetic downsampled supervision.
    """
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.L1Loss() # L1 Loss prevents blurring better than MSE
    
    print(f"Starting internal learning on {device} for {epochs} epochs...")
    model.train()
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_idx, (img0, img2, target) in enumerate(dataloader):
            img0 = img0.to(device)
            img2 = img2.to(device)
            target = target.to(device)
            
            # --- DETERMINISTIC STEP ---
            # Precompute flows. For internal learning, we predict t (target) from t-1 (img0) and t+1 (img2).
            flow_0_2 = compute_optical_flow(img0, img2) # flow from 0 to 2
            flow_2_0 = compute_optical_flow(img2, img0) # flow from 2 to 0
            
            # Approximate flows to the middle frame (multiply by 0.5 assuming linear motion)
            flow_0_1 = flow_0_2 * 0.5
            flow_2_1 = flow_2_0 * 0.5
            
            # Warp the reference frames to the middle timestamp to create drafts
            warped_img0 = warp(img0, flow_0_1)
            warped_img2 = warp(img2, flow_2_1)
            
            # --- DEEP NETWORK STEP ---
            optimizer.zero_grad()
            output = model(img0, img2, warped_img0, warped_img2)
            
            # Compute loss and update weights
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}")
        
    print("Internal learning complete!")
    return model

def infer(model, img0, img2, device='cpu'):
    """
    Given two frames (img0 and img2) as (1, C, H, W) tensors, 
    generates and returns the intermediate frame.
    """
    model.eval()
    with torch.no_grad():
        img0 = img0.to(device)
        img2 = img2.to(device)
        
        # Precompute flows. 
        flow_0_2 = compute_optical_flow(img0, img2) # flow from 0 to 2
        flow_2_0 = compute_optical_flow(img2, img0) # flow from 2 to 0
        
        # Approximate flows to the middle frame
        flow_0_1 = flow_0_2 * 0.5
        flow_2_1 = flow_2_0 * 0.5
        
        # Warp the reference frames to the middle timestamp to create drafts
        warped_img0 = warp(img0, flow_0_1)
        warped_img2 = warp(img2, flow_2_1)
        
        # Generate the intermediate frame
        output = model(img0, img2, warped_img0, warped_img2)
        
    return output
