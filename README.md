# ETV-Bench

ETV-Bench studies numerical fidelity in charts through expected values (E), printed text labels (T), and visual encodings (V), with four controlled states and 12 synthetic chart subtypes.

## Contents

- `generation/`: synthetic chart templates, four-state construction, and rendering.
- `evaluation/`: auditing, numerical reading, NLS and evidence-based deterministic auditing functions.
- `prompts/`: archived formal prompt registry. Task and version provenance should be verified against the original experimental requests.
- `samples/`: one synthetic chart and its annotation.
- `configs/`, `calibration/`, `formal_benchmark/`: renderer and sampling configuration.

## Setup and generation

Requires Python 3.10 or later. In a fresh environment:

```bash
python -m pip install -r requirements.txt
python -m generation.formal_benchmark_v2 --mode manifest --config-file formal_benchmark/preparation_v2/config/formal_sampling_config.json --output-dir output/manifest
python -m generation.formal_benchmark_v2 --mode render-subset --config-file formal_benchmark/preparation_v2/config/formal_sampling_config.json --output-dir output/manifest --render-output-dir output/subset
python -m generation.formal_benchmark_v2 --mode render-full --config-file formal_benchmark/preparation_v2/config/formal_sampling_config.json --output-dir output/manifest --render-output-dir output/full --confirm-full-render-2304
```

The manifest contains 576 base cases and 2,304 state rows; the subset renders 96 images across all 12 subtypes. This release's subset generation and a single-record evaluation smoke check were run locally. Full 2,304-image byte-for-byte reproduction and equivalence to all later v2.1 repair/annotation steps have not yet been verified. Do not overwrite a frozen dataset.

## Data and evaluation

Synthetic annotations are JSON objects with `image_id`, `base_id`, `state`, `chart_type`, `values` (member/series IDs and E, T, V), and `error_events`. For scoring use `evaluation.evaluate.score_error_detection`, `score_reading`, and `audit_from_predictions`; `evaluation.nls.normalized_label_shift` computes the signed shift for valid conflicts and returns `None` when undefined. Ground truth must be identity-aligned before scoring.

The full 2,304 synthetic images and 360 real-world chart images are planned for release after paper acceptance through Hugging Face or GitHub Releases. The real-world images derive from Pew Research Center charts and require rights review before redistribution. Hosting URL: to be announced.

Repository: https://github.com/kklaire34/ETV-Bench

## Citation

```bibtex
@misc{etvbench,
  title = {ETV-bench: A Controlled Benchmark for Visual-Encoding Verification in Charts},
  author = {Qiu, Ruohan and Yang, Dingkang and Zhu, Xiaoguang and Liu, Yang and Liu, Jun},
  note = {Manuscript; publication details to be announced}
}
```
