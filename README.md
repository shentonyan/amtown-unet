# AMtown U-Net Pipeline

Minimal GitHub-ready package for training and evaluating AMtown semantic segmentation with U-Net.

## Included files

- `amtown_pipeline.py`: train / benchmark / eval entrypoint
- `unet/`: local U-Net model code
- `utils/dice_score.py`: Dice loss implementation
- `results/amtown_evaluation_report.json`: latest evaluation result on `AMtown02`
- `LICENSE`: copied from the original upstream `Pytorch-UNet` project

## Dataset layout

This repo does **not** include data. Re-download your dataset and place it exactly like this:

```text
/home/daism/unet_dataset/
├── cmap.py
├── interval5_AMtown01/
│   └── interval5_CAM/
│       └── *.jpg
├── interval5_AMtown02/
│   └── interval5_CAM/
│       └── *.jpg
├── interval5_AMtown03/
│   └── interval5_CAM/
│       └── *.jpg
└── interval5_CAM_label/
    ├── interval5_AMtown01/
    │   └── interval5_CAM_label_id/
    │       └── *.png
    ├── interval5_AMtown02/
    │   └── interval5_CAM_label_id/
    │       └── *.png
    └── interval5_AMtown03/
        └── interval5_CAM_label_id/
            └── *.png
```

Current split convention inside `amtown_pipeline.py`:

- train: `AMtown01` + `AMtown03`
- test: `AMtown02`

## Important path note

The current script uses absolute paths:

- dataset root: `/home/daism/unet_dataset`
- output root: `/home/daism/unet_minimal/...`

Before publishing to GitHub, you should usually replace them with relative paths or CLI arguments.

## Environment

Install dependencies:

```bash
pip install -r requirements.txt
```

If you install PyTorch from the official wheel index for your own CUDA version, adjust the three torch package versions in `requirements.txt` if needed.

## Train

Example command used in this project:

```bash
python amtown_pipeline.py \
  --mode train \
  --epochs 130 \
  --batch-size 8 \
  --accum-steps 16 \
  --num-workers 8 \
  --scale 0.25 \
  --lr 5e-5 \
  --val-percent 0.1 \
  --seed 42 \
  --checkpoint-every 5 \
  --output-dir /home/daism/unet_minimal/amtown_outputs_130ep_weighted
```

## Evaluate

Minimal eval-only mode has been added.

```bash
python amtown_pipeline.py \
  --mode eval \
  --resume /home/daism/unet_minimal/amtown_outputs_130ep_weighted/checkpoints/best_model.pth \
  --batch-size 8 \
  --num-workers 8 \
  --scale 0.25 \
  --val-percent 0.1 \
  --seed 42 \
  --output-dir /home/daism/unet_minimal/amtown_outputs_130ep_weighted
```

## Latest metrics on `AMtown02`

From `results/amtown_evaluation_report.json`:

- Dice: `67.43`
- mIoU: `64.49`
- FWIoU: `95.48`

## Suggested GitHub upload contents

Upload this folder structure:

```text
amtown_github/
├── .gitignore
├── LICENSE
├── README.md
├── amtown_pipeline.py
├── requirements.txt
├── results/
│   └── amtown_evaluation_report.json
├── unet/
│   ├── __init__.py
│   ├── unet_model.py
│   └── unet_parts.py
└── utils/
    └── dice_score.py
```

## Files you probably should NOT upload

- raw dataset images and masks
- `train.log`
- all `checkpoints/*.pth` unless you explicitly want to publish weights
- `__pycache__/`
- temporary outputs

## Attribution

This project uses the U-Net implementation from the upstream `Pytorch-UNet` project. Keep the included `LICENSE` and, if you publish publicly, mention the upstream source in your repository description or README.
