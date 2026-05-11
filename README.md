# Barnacles Data Challenge

This repo is my prototype for counting barnacles in images.

The core idea is simple: instead of training a full object detector, I convert each labeled image into a single number (how many barnacles are in it) and train a CNN regressor to predict that count.

All main work is in `Main.ipynb`.

## What is in this repository

- `Main.ipynb`  
  End-to-end workflow: build dataset pairs, train model, evaluate, plot results, and run prediction on unseen images.
- `TASK.md`  
  The original challenge instructions.
- `requirements.txt`  
  Python dependencies used in the notebook.
- `Analyze/metrics_summary.txt`  
  Saved test metrics from the notebook output.
- `DataSet/`  
  Data used by the notebook:
  - `DataSet/Web_DataSets/images`
  - `DataSet/Web_DataSets/labels`
  - `DataSet/DALI_DataSets/`
  - `DataSet/ProgressData/` (generated crop/debug outputs)
- `Model/`  
  Trained checkpoint path used by the notebook: `Model/barnacle_cnn_regressor_best.pt`.

## Approach

### 1) Turn YOLO labels into count targets

In `Main.ipynb`, each YOLO `.txt` file is parsed and each valid object row is counted.  
Image and label files are matched by stem to create `(image, label, count)` training pairs.

Paths used in notebook:

- `ROOT = Path("DataSet/Web_DataSets")`
- `IMAGES_DIR = ROOT / "images"`
- `LABELS_DIR = ROOT / "labels"`

### 2) Train a small CNN regressor

Model: `SmallCNNRegressor` (defined in notebook)

- 3 convolution blocks
- adaptive average pooling
- small MLP head that outputs one value (predicted count)

Training settings in notebook:

- `SEED = 42`
- `IMG_SIZE = 224`
- `BATCH_SIZE = 16`
- `EPOCHS = 100`
- `LR = 1e-3`
- `WEIGHT_DECAY = 1e-4`
- `DEVICE = "cuda" if torch.cuda.is_available() else "cpu"`

Split strategy:

- 70% train / 15% val / 15% test (`random_split(..., manual_seed(SEED))`)

Best model by validation MAE is saved to:

- `Model/barnacle_cnn_regressor_best.pt`

### 3) Evaluate and inspect results

The notebook writes:

- `Analyze/loss_curve.png`
- `Analyze/mae_curve.png`
- `Analyze/count_distribution.png`
- `Analyze/pred_vs_true.png`
- `Analyze/error_distribution.png`
- `Analyze/metrics_summary.txt`

It also includes a crop helper (OpenCV) and tiled inference utility for unseen images, writing intermediate files to `DataSet/ProgressData/`.

## Environment and dependencies

Python version recorded in notebook metadata: `3.13.11`

Install dependencies:

```bash
pip install -r requirements.txt
```

`requirements.txt` is unpinned, so exact versions may differ across machines.

## How to run

From the project root:

```bash
cd /Users/lishi/Desktop/Dartmouth/DALILAB/Barnacles_DATA_Challenge
pip install -r requirements.txt
jupyter notebook Main.ipynb
```

Run cells from top to bottom.

## How to reproduce results

1. Make sure these folders exist and contain data:
   - `DataSet/Web_DataSets/images`
   - `DataSet/Web_DataSets/labels`
2. Run all cells in `Main.ipynb` in order.
3. Check generated outputs:
   - metrics: `Analyze/metrics_summary.txt`
   - plots: `Analyze/`
   - checkpoint: `Model/barnacle_cnn_regressor_best.pt`

Optional non-interactive execution:

```bash
jupyter nbconvert --to notebook --execute Main.ipynb --output Main.executed.ipynb --ExecutePreprocessor.timeout=3600
```

## Current metrics in this repo

From `Analyze/metrics_summary.txt`:

- MAE: `0.969682`
- RMSE: `3.717886`
- R2: `0.083685`
- Within1Acc: `0.951220`

## Conclusions and learning

This baseline works as a quick counting prototype.  
The high `Within1Acc` is encouraging for approximate counting, but the lower `R2` shows there is still room to improve consistency across the full range of counts.

What I learned while building this:

- how to work with YOLO-format label files
- how to turn detection annotations into regression targets
- why fixed seeds and clear output paths matter for reproducibility

## Template reference

README writing style was adapted from: [CharlieSL1/DreamPillow](https://github.com/CharlieSL1/DreamPillow)