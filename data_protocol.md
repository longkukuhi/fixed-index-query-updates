# Data protocol

## Evaluation collections

| Dataset ID | Evaluation split | Queries | Gallery images | Positive pairs | Bootstrap unit |
| --- | --- | ---: | ---: | ---: | --- |
| `coco_heldout` | Disjoint held-out M-BEIR MS-COCO panel | 6,662 | 5,000 | 6,662 | Image |
| `fashion200k` | M-BEIR Fashion200K task 0 test, full gallery | 1,719 | 201,824 | 4,847 | Query |
| `visualnews` | M-BEIR VisualNews task 0 test, full gallery | 19,995 | 542,246 | 20,000 | Query |
| `rsicd_test` | Original RSICD test split | 5,465 | 1,093 | 5,465 | Image |

COCO, Fashion200K, and VisualNews use M-BEIR revision `023f7cc5425e15e3c93f6146f7295c28eae767dc`. Fashion200K and VisualNews follow the query and candidate order in their upstream JSONL files. Fashion200K matches the official task-0 relevance judgments to the positives listed in each query. VisualNews uses the official positive list in each query. RSICD uses revision `fc33b4555e4baa4d2f05ff0449479c89da2eeac2`. It retains test images in annotation order and sentences in their original order within each image. The companion registry gives the upstream paths, checksums and expected coverage. [M-BEIR](https://huggingface.co/datasets/TIGER-Lab/M-BEIR) · [RSICD](https://github.com/201528014227051/RSICD_optimal) · [Input registry](data_sources.json)

The COCO source training set contains 8,192 captions and 5,960 images. The source development set contains 24,608 captions and 5,000 images and retains all labeled positives for each query. We construct the held-out panel from the first four M-BEIR training shards. We keep unused task-0 queries with exactly one labeled positive, deduplicate normalized captions, and require zero overlap with the training, development and official test inputs by query ID, image ID, normalized caption and image content hash. We take the first 5,000 eligible images in the seed-42 hash order and retain their 6,662 eligible captions. The included ID file records the frozen query order, gallery order and positive match for each query. [COCO held-out split](splits/coco_heldout.csv)

## Rebuild the ordered evaluation manifests

Use Python 3 and the file locations listed under `inputs` in the [input registry](data_sources.json). Place the pinned files in that directory structure under the source root. For M-BEIR, the files use the Hugging Face dataset's `resolve/<revision>/<path>` layout. For RSICD, get `dataset_rsicd.json` from the pinned Git revision. The script accepts gzip-compressed metadata with a `.gz` suffix and verifies the checksum of the decompressed bytes.

```sh
python3 scripts/build_manifests.py coco_heldout --output reproduced/coco
python3 scripts/build_manifests.py fashion200k --source-dir /path/to/M-BEIR --output reproduced/fashion200k
python3 scripts/build_manifests.py visualnews --source-dir /path/to/M-BEIR --output reproduced/visualnews
python3 scripts/build_manifests.py rsicd_test --source-dir /path/to/RSICD --output reproduced/rsicd
```

Each command writes `gallery_ids.csv` and `positives.csv` to a new directory. The gallery and query indices are zero-based. The positives file contains one row per relevant query–image pair. Use the generated order to align embeddings and labels.

Obtain images and captions under the respective upstream terms. COCO publishes its annotations under CC BY 4.0 and provides separate terms for images. [COCO terms](https://cocodataset.org/dataset/termsofuse.htm) · [Fashion200K](https://github.com/xthan/fashion-200k) · [VisualNews](https://github.com/FuxiaoLiu/VisualNews-Repository) · [RSICD](https://github.com/201528014227051/RSICD_optimal)

## Scoring and selection

- **Ranking.** Rank a fixed image gallery by exact FP32 inner product with TF32 disabled. Break tied scores by the frozen gallery order. A query hits at depth `k` if any labeled positive is among the `k` highest-ranked candidates.
- **Calibration.** Estimate the mean query vector on COCO development data. Subtract the selected coefficient `a` times that mean and normalize the resulting query vector. Select `a` independently for the original and each update on development Recall@5 over `0, 0.25, 0.40, 0.50, 0.60, 0.75, 0.90, 0.95, 0.975, 0.99, 1, 1.01, 1.025, 1.05`. Break ties toward smaller coefficients.
- **Updates.** Ordinary LoRA uses rank eight in the last four text MLP output projections for 512 source training steps. Scaled LoRA multiplies the fitted weight update by `λ`. Full-text fine-tuning updates the CLIP ViT-L/14 text tower. Interpolation applies a fraction `λ` of that full update. Distilled LoRA uses the frozen original's scores as its teacher and varies the distillation strength `β`. For each update family, development Recall@5 selects the hyperparameter. All methods use the same frozen image vectors within each paired comparison.
- **Paired metrics.** Recall percentage is 100 times the hit count divided by the number of queries. Gain is updated recall minus calibrated-original recall in percentage points. A positive flip turns a reference miss into an update hit. A negative flip turns a reference hit into an update miss. Rank-direction counts compare first-positive ranks regardless of cutoff depth.
- **Intervals.** The manuscript reports paired percentile 95% intervals from 10,000 bootstrap draws with seed 42. COCO and RSICD resample image groups. Fashion200K and VisualNews resample queries. The CSV preserves the reported intervals at table or figure precision where provided. An empty interval field denotes an unreported interval in this release.

## Result tables

In [`main_results.csv`](main_results.csv), the row key is the dataset, backbone, training seed, update family and applicable coefficient. Each row carries the calibrated-original and updated counts at depth five. The `selected_on_coco_dev` field indicates the selected coefficient within its update family, including single-setting families. The original and update calibration columns record the query-mean subtraction coefficient. Percentages and gains are calculated directly from integer hit counts. The three-seed summaries use the mean and minimum–maximum of the three separate paired gains.

In [`gallery_ablation.csv`](gallery_ablation.csv), `candidate_images` counts the retained images including positives. All comparisons use models fitted with seed 42. The full-catalog counts on each row refer to the same encoders, queries and cutoff.

| Gallery strategy | Candidate construction |
| --- | --- |
| `full_catalog` | All images in the fixed gallery. |
| `uniform_positive_preserving` | All labeled positives and uniformly sampled distractors without replacement. Candidate sizes run from 1,000 to 100,000. There are 20 draws per size through 20,000 images and five draws for 50,000 and 100,000. The count columns contain observed means. The expected-hit columns use the hypergeometric probability that at most `k - 1` sampled distractors outrank the first positive in the full ranking. |
| `query_hash_5k` | Each Fashion200K query keeps its positives and fills the remaining slots in a fixed seeded SHA-256 ordering of candidates. |
| `shared_5k` | One Fashion200K gallery retains the 4,847 labeled images and 153 distractors for all queries. |
| `calibrated_original_pool` | Each query keeps its positives and fills the remaining slots from the ranking of the same backbone's calibrated original encoder. |
| `heldout_backbone_pool` | Each query keeps its positives and fills the remaining slots from an uncalibrated held-out backbone's ranking. CLIP ViT-L/14 and SigLIP 2 use CLIP ViT-B/16. CLIP ViT-B/16 uses CLIP ViT-L/14. |
| `two_heldout_backbone_pool` | Each query keeps its positives and fills the remaining slots by round-robin merging two held-out backbone rankings. |

The two encoders in a paired row score the same candidate set. Flip counts appear only when paired flip evidence is included. The `flip_query_overlap_with_full` field counts queries that flip in both the reduced and full gallery at the same cutoff.

Run `python3 scripts/verify_results.py` to check hit counts, percentage-point changes, flip arithmetic, seed coverage and agreement between the result tables. The check also verifies exact VisualNews Recall@1, 5 and 10 at 2,000 candidates for the released calibrated-original pools. Use `shasum -a 256 -c SHA256SUMS` to check the release files.
