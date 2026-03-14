# BiEncoder-ResMambaUNet: Dual Encoder Framework Leveraging Residual Mamba Blocks and Multi-Level Semantic Convolutional Features for Polyp Segmentation


## 📝 Abstract  
Accurate segmentation of colorectal polyps is crucial for early cancer detection but remains challenging due to significant variability in appearance and indistinct boundaries. We propose **BiEncoder-ResMambaUNet**, a dual-encoder architecture designed to enhance segmentation accuracy and generalizability across diverse clinical settings. The first encoder leverages a pre-trained EfficientNet to extract high-level semantic features, refined via Depthwise Separable Convolutions and a transformer block for improved global context. The second encoder, **ReSEVM**, integrates Residual, Squeeze-and-Excitation (SE), and VSS Mamba blocks to capture fine-grained textures and local details. A transformer-based fusion module merges complementary encoder features, while a gated decoder with adaptive skip connections reconstructs precise polyp boundaries. Experiments on Kvasir-SEG, CVC-ClinicDB, and BKAI-IGH show consistent outperformance over existing methods, with gains of **0.3%** in Dice and **0.7** in Precision, underscoring the model’s robustness and clinical reliability. 
## Architecture

The proposed **BiEncoder-ResMambaUNet** employs a dual-encoder structure combining **EfficientNetB4** and **ReSEVM**. It incorporates depthwise transformer blocks for efficient fusion of multi level features. 


<p align="center">
  <img src="media\BiEncoder_resMambaUnet_architecure.png" alt="BiEncoder_resMambaUnet Architecture" width="700"/>
</p>

## 📊 Results

BiEncoder-ResMambaUNet demonstrates significant improvements in segmentation performance over existing models. It consistently achieves higher Dice scores, IoU, and Precision metrics across test datasets such as Kvasir-SEG and CVC-ClinicDB and BKAI-IGH.

Below is a qualitative result showcasing input image, ground truth, and predicted mask side-by-side:

<p align="center">
  <img src="media\visualizationsPremi.drawio.png" alt="BiEncoder-ResMambaUNet Segmentation Output" width="700"/>
</p>

**Quantitative Evaluation:**

| Dataset         | IoU  | DSC   | Recall | Precision | F2 Score |
|-----------------|-------|-------|--------|-----------|----------|
| **Kvasir-SEG**  | 0.8200| 0.901 | 0.8663 | 0.9387    | 0.8801   |
| **CVC-ClinicDB**| 0.8354| 0.910 | 0.9078 | 0.9128    | 0.8890   |
| **BKAI-IGH**    | 0.8579| 0.923 | 0.8971 | 0.9516    | 0.9070   |

> 📌 *Note: These results were obtained on the Kvasir-SEG, BKAI-IGH, and CVC-ClinicDB datasets using a 80/20 train-validation split.*



## 🔧 How to Use

Follow the steps below to train, test, visualize, or run inference using BiEncoder-resMambaUnet.

### 📦 1. Install Dependencies

We recommend using Python 3.10 or later.

```bash
pip install -r requirements.txt
```

> Optionally, install CPU-only PyTorch:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

---

### 📁 2. Dataset Structure

Prepare your dataset (e.g., Kvasir-SEG) in the following format:

```
dataset_root/
├── images/
│   ├── img1.jpg
│   ├── img2.jpg
│   └── ...
└── masks/
    ├── img1.jpg
    ├── img2.jpg
    └── ...
```

---

### 🚀 3. Train the Model

```bash
python main.py --train \
  --image_dir /path/to/images \
  --mask_dir /path/to/masks \
  --run_instance_name your_run_name
```

All training results (model checkpoint, logs) will be saved under:

```
results/train_results/your_run_name/
```

---

### 🔍 4. Visualize Predictions

```bash
python main.py --visualize \
  --checkpoint_path results/train_results/your_run_name/BiEncoder-resMambaUnet_best.pth \
  --image_dir /path/to/images \
  --mask_dir /path/to/masks \
  --run_instance_name your_vis_run
```

Visualization will be saved to:

```
results/visualization_results/your_vis_run/visualization.png
```

---

### 🧪 5. Evaluate on Test Set

```bash
python main.py --test \
  --checkpoint_path results/train_results/your_run_name/BiEncoder-resMambaUnet_best.pth \
  --image_dir /path/to/images \
  --mask_dir /path/to/masks \
  --run_instance_name test_run
```

Results are saved to:

```
results/test_results/test_run/test_metrics.csv
```

---

### 🤖 6. Run Inference on a Folder of Images

```bash
python main.py --inference \
  --checkpoint_path results/train_results/your_run_name/BiEncoder-resMambaUnet_best.pth \
  --image_dir /path/to/input_images \
  --run_instance_name infer_run
```

Predicted masks will be saved under:

```
results/inference_results/infer_run/
```

---

### ✨ Optional Arguments

- `--input_size 256 256` — Resize input images.
- `--num_samples 5` — For visualization.
- `--threshold 0.5` — Binarization threshold for mask predictions.

---

Feel free to explore or modify the pipeline via `main.py` for different use-cases.

---

---

## 👥 Contributors

We gratefully acknowledge the following contributors:

- **Sanjana Jhansi Ganji** — Lead Researcher & Developer  
- **Kaushal Sambanna** — Researcher, Dataset Preparation, Evaluation Support  
- **Srikanth Panigrahi** — Academic Guidance
- **Routhu Srinivasa Rao** - Guide

> Feel free to [open a pull request](https://github.com/Sanjana190/BiEncoder-ResMambaUnet/pulls) if you'd like to contribute!

---

## 📝 License

This project is licensed under the [MIT License](LICENSE).  
You are free to use, modify, and distribute this software with attribution.

---

## 📬 Contact

For queries, collaborations, or feedback:

- 📧 **Email:**  sanjanajhansi99@gmail.com, kaushal.sambanna@gmail.com
- 🧠 **LinkedIn:** [linkedin.com/in/kaushal-sambanna](https://www.linkedin.com/in/kaushal-sambanna-92b74a360/), [linkedin.com/in/sanjana-jhansi-ganji](https://www.linkedin.com/in/sanjana-jhansi-ganji-0a3b88364)  
- 💻 **GitHub Issues:** [Submit an issue](https://github.com/Sanjana190/BiEncoder-ResMambaUnet/issues)

---

⭐️ If you find this project useful, please consider starring the repository. It helps others discover it!
