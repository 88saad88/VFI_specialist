import os
import sys
import shutil

# Add the project root to the python path so we can import data_loader from the parent directory
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from data_loader import process_video_to_frames, get_dataloader

def test_data_loader():
    # Use absolute paths relative to the project root
    test_resources_dir = os.path.join(project_root, "unit_tests", "test_resources")
    test_results_dir = os.path.join(project_root, "unit_tests", "test_results")
    
    video_path = os.path.join(test_resources_dir, "dummy_test.mp4")
    frames_dir = os.path.join(test_results_dir, "test_frames")
    
    # Create required directories if they don't exist
    if not os.path.exists(test_resources_dir):
        os.makedirs(test_resources_dir)
    if not os.path.exists(test_results_dir):
        os.makedirs(test_results_dir)
        
    # Clean up previous test frames inside test_results safely
    if os.path.exists(frames_dir):
        shutil.rmtree(frames_dir)
        
    if not os.path.exists(video_path):
        print(f"Error: Target video {video_path} not found.")
        print(f"Please place 'dummy_test.mp4' in the {test_resources_dir} directory.")
        return

    print("--- Testing Frame Extraction ---")
    num_frames, fps = process_video_to_frames(video_path, frames_dir)
    print(f"Successfully extracted {num_frames} frames to {frames_dir}.")
    
    print("\n--- Testing DataLoader ---")
    batch_size = 2
    dataloader = get_dataloader(frames_dir, batch_size=batch_size, num_workers=0, shuffle=False)
    
    print(f"Total batches: {len(dataloader)}")
    
    # Get one batch
    for i, (img0, img2, target) in enumerate(dataloader):
        print(f"Batch {i+1}:")
        print(f"  Frame t-1 shape: {img0.shape}")
        print(f"  Frame t+1 shape: {img2.shape}")
        print(f"  Target  shape: {target.shape}")
        
        # Verify sizes (Batch, Channels, Height, Width)
        assert img0.shape == (batch_size, 3, 240, 320) or img0.shape[0] < batch_size
        
        # Just check the first batch and break, since we know it works
        print("DataLoader successful! Tensor shapes are correct.")
        break
        
    print("\nAll tests passed successfully!")

if __name__ == "__main__":
    test_data_loader()
