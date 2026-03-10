# Video Frame Interpolation via Internal Learning

This project implements a lightweight Video Frame Interpolation (VFI) pipeline that utilizes **Internal Learning**. Instead of pre-training on massive external datasets, the model treats the target video itself as the sole dataset, adapting directly to its specific aesthetics and motion at runtime.

### Architecture: The "Flow-Guided Lightweight Refiner"
The approach consists of two components:
1. **Deterministic Motion (OpenCV Farneback):** Extremely fast dense optical flow estimation that pre-aligns neighboring frames to "draft" the intermediate frame.
2. **Deep CNN Refiner (PyTorch):** A tiny convolutional network designed solely to blend optical flow drafts and fix residual artifacts. Because it only computes a localized fix, it has very few parameters and trains rapidly on local hardware.

---

## 🚀 Setup & Requirements

First, ensure you have the required dependencies installed. You will need PyTorch and OpenCV.

```bash
pip install torch torchvision opencv-python numpy matplotlib
```

---

## 🛠️ Usage Commands

### 1. Running the Main Pipeline (Internal Learning)
The core script `main.py` processes your video, builds the model, and executes the internal learning loop.

**Basic Usage:**
```bash
python main.py --video model_test/test_15fps.mp4 \
               --output_frames_dir results/my_frames \
               --epochs 15 \
               --batch_size 4 \
               --lr 0.001
```

### 2. Running Local Unit Tests
If you want to verify that your environment is working and the dataloader can successfully extract and batch frames, you can run the test suite using the generated dummy video.

**Note:** Ensure `unit_tests/test_resources/dummy_test.mp4` exists in your project.

```bash
python unit_tests/test_data_loader.py
```
This will strip the dummy video into frames inside `unit_tests/test_results/test_frames/` and verify the PyTorch tensor shapes.

### 3. Evaluating Results
To compute robust evaluation metrics against your ground truth video (like PSNR, SSIM, and LPIPS):

Ensure your original high-framerate target is placed at `benchmark/original/original30.mp4`.

```bash
python benchmark/evaluate.py --gt benchmark/original/original30.mp4 --pred results/output_interpolated.mp4
```
