<div align="center">

# DASF-Net and RAC-Soft-NMS

**Candidate Coverage and Ranking for Multi-Reader Chest X-Ray Detection**

Yuqian Zheng · Zhenyi Liu · Jiaxi Li

Computer Vision Course Project · AMIA Public Challenge 2026

[**Final report (PDF)**](paper/DASF-Net.pdf) · [**LaTeX**](paper/) · [**Code**](code/README.md) · [**Checkpoint**](https://github.com/wgyhm/CVPJ2026/releases/download/dasf-e1200-final/DASF-Net-E1200-e116.pt) · [**Training logs**](https://github.com/wgyhm/CVPJ2026/releases/download/dasf-e1200-final/logs.zip) · [**Results**](results/summary_metrics.md)

</div>

Several radiologists can draw overlapping boxes around the same finding. In this challenge, two nearby predictions can match two distinct annotations. Suppressing one too early can cost a valid match.

We study two questions separately. **Which annotations does the detector cover?** And **how early do their first correct matches appear in the ranking?** On a fixed set of 38,110 validation candidates, RAC-Soft-NMS raised mAP₁₅ from **0.39079 to 0.39958** while preserving all 4,179 matched annotations.

## Course submission

| Material | Where to find it |
|---|---|
| Code and checkpoint | [Training and inference](code/README.md) · [E1200 configuration](code/configs/E1200.json) · [Epoch 116 EMA weights and checksum](checkpoints/links.md) |
| Training logs | [Loss and validation curves](paper/figures/Figure-S2.pdf) · [Curve data](paper/data/learning.csv) · [SwanLab run](https://swanlab.cn/@wgyhm/CVPJ/runs/p2964dfaf3c45f1fb2a9b019/chart) · [Offline logs for all 160 epochs](https://github.com/wgyhm/CVPJ2026/releases/download/dasf-e1200-final/logs.zip) |
| Final report | [DASF-Net and RAC-Soft-NMS](paper/DASF-Net.pdf) includes the main text and references on pages 1–8 and supplementary material on pages 9–13. |

The offline archive includes the per-epoch training and validation metrics (`results.csv`), training settings (`args.yaml` and `resolved.json`), and the original console log. See the [checksums](checkpoints/links.md) to verify the archive and checkpoint.

## Method

[![DASF-Net architecture showing residual ASFF at P3, the stride-4 detail branch and RAC-Soft-NMS at inference](paper/figures/F02.png)](paper/figures/F02.pdf)

- **[DASF-Net](code/scripts/paper16_models.py)** refines the stride-8 feature map with residual adaptive spatial feature fusion (ASFF). A stride-4 branch combines this map with shallow features, giving the detector four prediction scales.
- **[Radiograph-aware augmentation](code/scripts/paper16_augment.py)** accounts for anatomical direction and lesion size. It tracks how much of each box remains visible across successive crops and filters severely clipped boxes.
- **[RAC-Soft-NMS](code/scripts/rac.py)** adjusts scores using support from nearby predictions and class-specific overlap patterns learned from training annotations. It needs no extra training and keeps every selected box, class and coordinate intact.

[![Spatial support, cross-reader overlap distributions and class-specific score multipliers](paper/figures/F02d.png)](paper/figures/F02d.pdf)

## Main results

The released **E1200** model was trained from scratch for 160 epochs on 6,858 radiographs with seed 42. We selected the epoch-116 EMA checkpoint using Gaussian Soft-NMS (σ = 0.5). Each row below uses that same checkpoint.

| Post-processing | Val mAP₁₅ ↑ | Kaggle Private ↑ |
|:---|---:|---:|
| Gaussian Soft-NMS (σ = 0.5) | 0.38675 | 0.485 |
| Gaussian Soft-NMS (σ = 0.3) | 0.39079 | 0.471 |
| **RAC-Soft-NMS (σ = 0.3)** | **0.39958** | **0.497** |

At the same Gaussian width (σ = 0.3), reranking adds **0.00879** validation mAP₁₅. Spatial support accounts for most of the gain. Across three matched seeds, DASF-Net covers more large annotations than YOLO26l and scores higher on average on the private leaderboard, with lower mean validation mAP₁₅. See the [paper](paper/DASF-Net.pdf) for the full comparisons.

## Reproduce the submission

Use Linux, Python 3.12 and an NVIDIA GPU for training. Download the [challenge data](https://www.kaggle.com/competitions/amia-public-challenge-2026/data) and extract it with the original directory layout. The folder specified by `AMIA_DATA` should contain `train.csv`.

```bash
git clone https://github.com/wgyhm/CVPJ2026.git
cd CVPJ2026/code
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
export AMIA_DATA=/absolute/path/to/amia-public-challenge-2026
python scripts/prepare.py
```

Download the [checkpoint](https://github.com/wgyhm/CVPJ2026/releases/download/dasf-e1200-final/DASF-Net-E1200-e116.pt) into `checkpoints/` at the repository root. From `code/`, run validation and export the test submission.

```bash
CKPT=../checkpoints/DASF-Net-E1200-e116.pt
SHA=edad127b04d1662a0b853ca9ec1f19664e5dfaf45232812d1e09bfef300633e4
./run_eval.sh --weights "$CKPT" --sha256 "$SHA" --device 0
./run_predict.sh --weights "$CKPT" --sha256 "$SHA" --device 0
```

The validation report is written to `code/outputs/E1200/val/report.json` and the submission to `code/outputs/E1200/test/rac.csv`. To train from scratch, run `./run_train.sh --device 0` from `code/`.

The [reproduction guide](code/README.md) also covers CPU checks and replaying the [archived predictions](https://github.com/wgyhm/CVPJ2026/releases/tag/dasf-e1200-final) without running the model. See the [checkpoint record](checkpoints/links.md) for checksums and the [results](results/summary_metrics.md) for submission IDs.

## Citation

```bibtex
@misc{zheng2026dasf,
  title  = {{DASF-Net} and {RAC-Soft-NMS}: Candidate Coverage and Ranking for Multi-Reader Chest X-Ray Detection},
  author = {Zheng, Yuqian and Liu, Zhenyi and Li, Jiaxi},
  year   = {2026},
  note   = {Computer Vision course project, AMIA Public Challenge 2026},
  url    = {https://github.com/wgyhm/CVPJ2026}
}
```

## Acknowledgements

This project uses the AMIA challenge subset of VinDr-CXR and builds on Ultralytics YOLO26, ASFF and Soft-NMS. The [bibliography](paper/references.bib) lists the original work.
