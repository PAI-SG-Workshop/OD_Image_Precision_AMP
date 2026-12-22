# OD_Image_Precision_AMP

**Phase 2 item `MixedPrecision` - S-verification (works + converges on simple data) on FashionLetters36**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled data named above; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| MixedPrecision | M01 perception.detection | supervised | from_scratch | pass | 0.602 mean over 8 seeds (range 0.573 - 0.670) |

## Method

CenterNet trained with fp16 autocast + GradScaler (losses kept in fp32); same data, schedule and seed as the fp32 reference.

Paper: Micikevicius et al., Mixed Precision Training, ICLR 2018 (arXiv:1710.03740)

## Results (FL36 test, 1,024 images)

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| amp_fp16 | 777 | pass | mAP50_FL36_36cls | 0.670 | 8.250 -> 0.855 | 0.61 | sec_per_epoch=72.200, peak_vram_gb=0.840, params=14434489 |
| amp_fp16_s778 | 778 | pass | mAP50_FL36_36cls | 0.606 | 8.229 -> 0.881 | 0.60 | sec_per_epoch=71.600, peak_vram_gb=0.840, params=14434489 |
| amp_fp16_s779 | 779 | pass | mAP50_FL36_36cls | 0.573 | 7.916 -> 0.910 | 0.59 | sec_per_epoch=70.200, peak_vram_gb=0.840, params=14434489 |
| amp_fp16_s780 | 780 | pass | mAP50_FL36_36cls | 0.574 | 7.570 -> 0.909 | 0.60 | sec_per_epoch=71.700, peak_vram_gb=0.840, params=14434489 |
| amp_fp16_s781 | 781 | pass | mAP50_FL36_36cls | 0.598 | 8.173 -> 0.900 | 0.60 | sec_per_epoch=71.200, peak_vram_gb=0.840, params=14434489 |
| amp_fp16_s782 | 782 | pass | mAP50_FL36_36cls | 0.583 | 7.696 -> 0.914 | 0.59 | sec_per_epoch=70.300, peak_vram_gb=0.840, params=14434489 |
| amp_fp16_s783 | 783 | pass | mAP50_FL36_36cls | 0.623 | 7.976 -> 0.885 | 0.59 | sec_per_epoch=70.600, peak_vram_gb=0.840, params=14434489 |
| amp_fp16_s784 | 784 | pass | mAP50_FL36_36cls | 0.588 | 8.773 -> 0.897 | 0.59 | sec_per_epoch=70.500, peak_vram_gb=0.840, params=14434489 |

Reference - fp32 reference:

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| base_fp32 | 777 | pass | mAP50_FL36_36cls | 0.578 | 7.828 -> 0.908 | 0.83 | sec_per_epoch=98.600, peak_vram_gb=0.840, params=14434489 |
| base_fp32_s778 | 778 | pass | mAP50_FL36_36cls | 0.607 | 7.858 -> 0.893 | 0.83 | sec_per_epoch=98.800, peak_vram_gb=0.840, params=14434489 |
| base_fp32_s779 | 779 | pass | mAP50_FL36_36cls | 0.587 | 7.513 -> 0.915 | 0.81 | sec_per_epoch=97.000, peak_vram_gb=0.840, params=14434489 |
| base_fp32_s780 | 780 | pass | mAP50_FL36_36cls | 0.591 | 7.302 -> 0.915 | 0.86 | sec_per_epoch=102.600, peak_vram_gb=0.840, params=14434489 |
| base_fp32_s781 | 781 | pass | mAP50_FL36_36cls | 0.640 | 7.760 -> 0.852 | 0.86 | sec_per_epoch=102.600, peak_vram_gb=0.840, params=14434489 |
| base_fp32_s782 | 782 | pass | mAP50_FL36_36cls | 0.568 | 7.293 -> 0.925 | 0.84 | sec_per_epoch=100.500, peak_vram_gb=0.840, params=14434489 |
| base_fp32_s783 | 783 | pass | mAP50_FL36_36cls | 0.601 | 7.605 -> 0.879 | 0.84 | sec_per_epoch=100.400, peak_vram_gb=0.840, params=14434489 |
| base_fp32_s784 | 784 | pass | mAP50_FL36_36cls | 0.605 | 8.330 -> 0.880 | 0.85 | sec_per_epoch=100.900, peak_vram_gb=0.840, params=14434489 |

S verdict rule: completed; training loss of the last 10 % of the steps <= 0.8 x the first 10 % (1.05 for a fine-tune that starts from a converged model, 0.95-1.0 for adaptation); value >= the job's minimum (stored in `results/<run>/result.json`). `loss.jsonl` holds every step.

## Weights (Release v1.0)

| file | run | SHA-256 |
|---|---|---|
| amp_fp16_model.pth | amp_fp16 | `f5edc1917197b7d29bd98ff76ef1b4f1c747281cfa9bce47e086845e16d99048` |

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code && python data_prep.py fl36c && python data_prep.py semseg   # derived FL36-C / FL36_SemSeg
python det_train.py --method amp --name amp_fp16 --epochs 30 --lr 0.0001
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. Detector, data, loss, post-processing and mAP50 come unchanged from Statera-Workshop/OD_Image_1-Stage_CenterNet (commit f323948); `code/` adds only the method and the per-step loss log.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- The data are small and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.
