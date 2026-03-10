# Video Frame Interpolation via Internal Learning

This project implements a lightweight Video Frame Interpolation (VFI) pipeline utilizing **Internal Learning**. 

Traditional VFI models require massive external datasets to learn general motion dynamics. In contrast, this pipeline treats the target video itself as the sole dataset. It learns and adapts directly to the specific aesthetics, textures, and motion inherent to that single video at runtime, allowing for high-quality, artifact-free upsampling (e.g., converting 15fps to 30fps) with a very small neural network.

### Architecture: The "Flow-Guided Lightweight Refiner"
The approach is a hybrid of deterministic algorithms and deep learning:
1. **Deterministic Motion (OpenCV Farneback):** Extremely fast dense optical flow estimation that computes motion vectors between frames $t-1$ and $t+1$. It warps these frames to draft the intermediate frame $t$.
2. **Deep CNN Refiner (PyTorch):** A tiny convolutional network designed solely to blend the optical flow drafts and fix residual artifacts (like occlusions or blurry edges). Because it only computes a localized fix instead of hallucinating an entire image from scratch, it has very few parameters and trains rapidly on local hardware.

---

## 📂 Project Structure

The workspace is organized into modular domains to keep inputs, outputs, and tests cleanly separated:

* **`main.py`**: The core execution script that orchestrates extraction, training, generation, and reassembly.
* **`data_loader.py`**: Contains functions to rip MP4s into PNG frames, PyTorch Datasets/DataLoaders for Triplet supervision, and MP4 reassembly logic.
* **`model.py`**: Contains the OpenCV Optical Flow pipeline, the PyTorch `TinyVFINet` architecture, and the internal learning training loop.
* **`model_test/`**: Drop your target low-framerate videos here (e.g., `test_15fps.mp4`).
* **`results/`**: The output directory governed by `main.py`. It holds extracted frames, interleaved frames, generated `.pth` weights, and the final high-framerate `.mp4`.
* **`benchmark/`**: Contains the robust metric evaluation script `evaluate.py`. Drop your ground truth targets here inside `benchmark/original/`.
* **`unit_tests/`**: Contains `test_data_loader.py` and a dummy test video for verifying the environment and PyTorch tensor pipelines.

---

## 🚀 Setup & Requirements

First, ensure you have the required dependencies installed. You will need PyTorch, OpenCV, and evaluation libraries:

```bash
pip install torch torchvision opencv-python numpy matplotlib scikit-image lpips
```

---

## 🛠️ Usage Commands

### 1. Generating a High-FPS Video (Internal Learning)
The core script `main.py` processes your video, adapts the CNN via internal learning, generates the intermediate frames, and stitches the high-FPS video back together.

Drop your target video into `model_test/` and run:

**Basic Usage:**
```bash
python main.py --video model_test/test_15fps.mp4
```

**Advanced Usage (Customizing Hyperparameters):**
You can control the batch size, learning epochs, and output directories. Because the network is lightweight and overfits to a single video, 10–20 epochs is usually sufficient.

```bash
python main.py --video model_test/test_15fps.mp4 \
               --output_frames_dir data/my_frames \
               --epochs 15 \
               --batch_size 4 \
               --lr 0.001
```
*Outputs will be saved in the `results/` folder.*

---

### 2. Evaluating Interpolation Quality
To compute robust evaluation metrics against a ground truth high-framerate video, use `evaluate.py`. 

**Metrics computed:**
* **PSNR**: Peak Signal-to-Noise Ratio (Pixel-level difference).
* **SSIM**: Structural Similarity Index (Structural change).
* **LPIPS**: Learned Perceptual Image Patch Similarity (The modern standard—uses an ImageNet-trained deep network to measure human perceptual similarity).

Place your actual 30fps target video inside `benchmark/original/` and run:
```bash
python benchmark/evaluate.py --gt benchmark/original/original30.mp4 --pred results/output_interpolated.mp4
```

---

### 3. Running Local Unit Tests
If you want to verify that your environment is working properly (OpenCV extraction, PyTorch Transforms, and DataLoader batching), you can run the localized test suite. 

It safely uses resources isolated in `unit_tests/test_resources/` and outputs to `unit_tests/test_results/`.

```bash
python unit_tests/test_data_loader.py
```
