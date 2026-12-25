# SGDSNet

**Spatially Guided Dual-Specialist Network** for ten-class vertebral lesion classification using multisequence MRI and 16 clinical variables.

This initial release provides the inference code and the trained checkpoint. It predicts **one MRI slice** at a time. Training and cohort preparation scripts are not included in this release.

## Quick start

Python 3.11 or newer:

```sh
pip install -r requirements.txt
python download_weights.py
python predict.py --image input.png --clinical examples/clinical.json --output prediction.json
```

Verified with PyTorch 2.8.0 and torchvision 0.23.0. CPU or CUDA is selected automatically; use `--device cpu` to force CPU inference.

`input.png` is an aligned **8-bit RGB PNG**, with **R = T1, G = T2, B = T2-FS**. The model uses a 256 x 256 full-slice input and a 512 x 512 ROI source. Supply the already prepared MRI intensities; the inference entry point resizes them without further intensity normalization. No manual lesion mask or TotalSpineSeg run is needed for this single-slice entry point.

Alternatively, provide three aligned 8-bit grayscale PNGs:

```sh
python predict.py --t1 T1.png --t2 T2.png --t2fs T2FS.png --clinical clinical.json --device cpu
```

The output contains the predicted class, all ten final probabilities and both specialists' probabilities. A specialist's `out_of_scope` output represents the classes outside its own group; it is not the final `Other` class.

## Clinical input

Provide the **raw, unnormalized** values using the keys in [examples/clinical.json](examples/clinical.json). That file contains illustrative values, not patient data. Use JSON `null` for unavailable values; the network includes trained missing-value embeddings.

| Key | Variable and units |
| --- | --- |
| `age` | Age in years |
| `gender` | Female = 0, male = 1 |
| `duration` | Symptom duration in days |
| `livestock` | Cattle/sheep contact, no = 0, yes = 1 |
| `tb` | History of tuberculosis, no = 0, yes = 1 |
| `tumor_hx` | History of tumor, no = 0, yes = 1 |
| `trauma` | Recent trauma, no = 0, yes = 1 |
| `hormone` | Long-term hormone use, no = 0, yes = 1 |
| `wbc` | White blood cell count, 10^9/L |
| `neu_pct` | Neutrophils, % |
| `lym` | Lymphocyte count, 10^9/L |
| `lym_pct` | Lymphocytes, % |
| `esr` | Erythrocyte sedimentation rate, mm/h |
| `crp` | CRP or hs-CRP, mg/L |
| `pct` | Procalcitonin, ng/mL |
| `alp` | Alkaline phosphatase, U/L |

## Class order

0. Brucellosis
1. Nonspecific infection
2. Spinal tuberculosis
3. Osteoporotic vertebral compression fracture
4. Malignant tumor
5. Benign tumor
6. Degenerative endplate changes
7. Schmorl's node
8. Normal
9. Other

## Weights

The checkpoint is attached in parts to [release v0.1.1](https://github.com/arronwyr/SGDSNet/releases/tag/v0.1.1). `download_weights.py` automatically combines the parts into `weights/sgdsnet.pth` and verifies the checksums in [weights/manifest.json](weights/manifest.json). The full model checkpoint contains the shared U-Net and both specialists; no separate initialization weights are required.

This repository is a research inference implementation.
