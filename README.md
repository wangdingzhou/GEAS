# GEAS

GEAS (Geospatial Efficient Adaptation with Slim decoder): accurate and efficient adaptation of a frozen DINOv3 ViT-L/16 backbone for high-resolution remote sensing semantic segmentation, evaluated on ISPRS Potsdam, ISPRS Vaihingen, LoveDA, and iSAID.

## Model weights

| Checkpoint | Metrics (no TTA) | Size | Download |
|---|---|---|---|
| ISPRS Potsdam | mIoU-5 88.16 / mF1-5 93.56 | 2.63 GB | [Baidu Netdisk](https://pan.baidu.com/s/1uknpZblgsf_Od74fNTtLmA?pwd=yw2x) (code: yw2x) |
| ISPRS Vaihingen | mIoU-5 85.63 / mF1-5 92.09 | 2.63 GB | [Baidu Netdisk](https://pan.baidu.com/s/175t1QIXdIvsBf5rnFIw-qg?pwd=22up) (code: 22up) |
| LoveDA | mIoU-7 57.07 / mF1-7 71.73 | 2.45 GB | [Baidu Netdisk](https://pan.baidu.com/s/1TqHpzxNUB-CDw_Q4QK_tBw?pwd=zwmn) (code: zwmn) |
| iSAID | mIoU-16 70.71 / mF1-16 81.83 / mIoU-15 68.81 | 2.63 GB | [Baidu Netdisk](https://pan.baidu.com/s/1_DjXNKZJhCO1iZ_4L2vaCQ?pwd=c697) (code: c697) |

Metrics use sliding-window inference (512x512 tiles, stride 256) with no test-time augmentation or post-processing. Checkpoints contain the full training state (model + optimizer); load the model/EMA weights for evaluation. The frozen DINOv3 backbone is not duplicated in the optimizer state.

## Repository layout

```
configs/eval/   model and data configuration for each dataset (for the released checkpoints)
configs/train/  training configuration (Potsdam)
src/            model, losses, datasets and augmentation
cross_dataset/  training entry and sliding-window evaluation
dinov3/         DINOv3 code (facebookresearch/dinov3; see dinov3/LICENSE.md)
checkpoints/    place the pretrained DINOv3 weights here
datasets/       place the datasets here
```

The expected directory layout for each dataset is documented at the top of the corresponding module (`src/dataset.py`, `src/dataset_potsdam.py`, `src/dataset_vaihingen.py`, `src/dataset_isaid.py`).

## Setup

```bash
pip install -r requirements.txt
```

Download the public DINOv3 ViT-L/16 (LVD-1689M) pretrained checkpoint into `checkpoints/` and update `backbone.checkpoint` in the configuration if the filename differs.

## Training

```bash
python cross_dataset/train_cross.py --config configs/train/potsdam.yaml
```

`configs/train/potsdam.yaml` is the full training configuration for the Potsdam model. Adapt `dataset_type`, `num_classes`, `data_root`, and `split_preset` for the other datasets. GPU selection uses `CUDA_VISIBLE_DEVICES`.

## Evaluation

```bash
python cross_dataset/eval_potsdam.py   --checkpoint CKPT --config configs/eval/potsdam.yaml   --tta none --scales none
python cross_dataset/eval_vaihingen.py --checkpoint CKPT --config configs/eval/vaihingen.yaml --tta none --scales none
python cross_dataset/eval_loveda.py    --checkpoint CKPT --config configs/eval/loveda.yaml    --tta none --scales none
python cross_dataset/eval_isaid.py     --checkpoint CKPT --config configs/eval/isaid.yaml     --tta none --scales none
```

The flags above select the reported no-TTA protocol: 512x512 tiles with stride 256, logit averaging over overlapping windows, and EMA weights. The evaluation scripts default to multi-scale plus flip TTA; passing `--tta none --scales none` disables both.

## License

The GEAS code in this repository is released under the MIT License (see `LICENSE`). The vendored `dinov3/` code is distributed under its own license; see `dinov3/LICENSE.md`.
