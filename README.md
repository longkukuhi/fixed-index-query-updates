# Evaluating and Controlling Query-Encoder Updates for a Fixed Image Index

This repository accompanies a study of query-encoder updates for text-to-image retrieval with a frozen image index. The study examines query calibration, cross-collection transfer, the size of weight updates, and how reducing the candidate gallery affects measured recall and query-level regressions.

## Evaluation data

| File | Contents |
| --- | --- |
| [Main results](main_results.csv) | 312 paired Recall@5 comparisons for four backbones and four datasets across training seeds 42–44. Each row includes the calibrated original and updated hit counts, gain, and positive and negative flips. |
| [Gallery ablations](gallery_ablation.csv) | 690 comparisons on Fashion200K and VisualNews covering exact full-catalog search, uniform positive-preserving samples, and reference pools. |
| [Data protocol](data_protocol.md) | Data sources, frozen evaluation order, metric definitions, and commands for rebuilding the evaluation manifests. |
| [COCO held-out split](splits/coco_heldout.csv) | Ordered query and image IDs for the 6,662-caption, 5,000-image held-out panel. |

Run the metric check with Python 3.

```sh
python3 scripts/verify_results.py
```

On VisualNews, the calibrated original CLIP ViT-L/14 hits 8,950 of 19,995 queries at depth five. Ordinary LoRA hits 8,469 queries, a loss of 2.41 points. Scaling the same update to half size raises the count to 9,095, a gain of 0.73 points over the calibrated original.

Use the upstream dataset pages for the images and text. The [input registry](data_sources.json) pins the metadata versions and records their SHA-256 checksums. [M-BEIR](https://huggingface.co/datasets/TIGER-Lab/M-BEIR) · [COCO](https://cocodataset.org/#download) · [Fashion200K](https://github.com/xthan/fashion-200k) · [VisualNews](https://github.com/FuxiaoLiu/VisualNews-Repository) · [RSICD](https://github.com/201528014227051/RSICD_optimal)
