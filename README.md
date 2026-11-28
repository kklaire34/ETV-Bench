# ETV-Bench

ETV-Bench is a controlled chart benchmark for numerical fidelity auditing. It separates expected values (E), printed numerical labels (T), and visual values (V) encoded by chart marks. S0 has E=T=V; S1 has E=V≠T; S2 has E=T≠V; S3 has T=V≠E. Twelve chart subtypes cover Length (L1–L6), Position (P1–P4), and Angle (A1–A2).

The synthetic benchmark contains 576 base cases and 2,304 images: 144 development cases / 576 images and 432 test cases / 1,728 images. The real-world extension contains 90 cases / 360 state images. See [benchmark overview](docs/benchmark_overview.md).

## Repository structure

- `generation/`: chart construction, rendering, and four-state manifest code.
- `calibration/`, `configs/`, `formal_benchmark/`: archived renderer, development, and formal-v2 sampling configurations.
- `evaluation/`: existing parsing, identity mapping, auditing, reading, and NLS utilities. `evaluation/run.py` is a limited local scoring helper, not a complete paper reproduction pipeline.
- `prompts/`: archived formal prompt registry.
- `samples/` and `examples/`: one synthetic chart and an illustrative prediction.
- `docs/`: dataset layout, evaluation protocol, and known reproduction constraints.

## Dataset Download

The complete dataset is hosted externally on [OneDrive](https://1drv.ms/u/c/2dae1f5a1900d566/IQBHBAZ2WZRsTIg7IyrG6VAtATVwGxkM5uWMtQcQPXvCwyM?e=InjTPW); full images and annotations are intentionally not included in GitHub. Open the link, download the package, extract `ETV-Bench-dataset-v1.0/` under `data/`, and verify the contents:

```bash
python -m evaluation.verify_dataset data/ETV-Bench-dataset-v1.0
```

The locally inspected package contains synthetic PNGs and JSONL annotations and real-world PNGs and case-level annotations; see [dataset documentation](docs/dataset.md). The OneDrive link returned an HTML page during checking, but an anonymous download was not verified. The local file checksums do not establish that the remote file is identical. Real-world charts are derived from Pew Research Center and require rights review before redistribution.

## Installation

Python 3.12 or later (the pinned NumPy requires Python 3.12+); in a fresh virtual environment run `python -m pip install -r requirements.txt`. Pinned versions were inspected in the existing Python 3.13 environment; a fresh installation has not yet been tested.

## Quick start: external predictions

```bash
python -m evaluation.run --metadata examples/sample_metadata.jsonl --predictions examples/predictions.jsonl --output results/example
python -m unittest discover -s tests -v
```

The entry point currently covers clean-valid direct auditing and independent reading per image; it exports per-image JSONL and direct-audit subtype pooled event metrics. It does not yet implement complete paper-level MRAE, NLS aggregation, Macro-12, paired bootstrap, or real-world case-level ingestion. The sample is illustrative and not an original model response. See [data format](docs/data_format.md), [protocol](docs/evaluation_protocol.md), and [reproducibility notes](docs/reproduction.md).

## Generation

```bash
python -m generation.formal_benchmark_v2 --mode manifest --config-file formal_benchmark/preparation_v2/config/formal_sampling_config.json --output-dir output/manifest
python -m generation.formal_benchmark_v2 --mode render-subset --config-file formal_benchmark/preparation_v2/config/formal_sampling_config.json --output-dir output/manifest --render-output-dir output/subset
```

These commands were run locally and generated 576 base rows / 2,304 state rows and a 96-image subset. Full byte-identical reproduction of the final v2.1 dataset has not been established. Historical development and calibration code is distinct from the formal dataset; see [reproduction](docs/reproduction.md).

## Licence and citation

`LICENSE` covers software; it does not grant a licence to third-party real charts. Synthetic data licence has not been independently established. See `CITATION.cff`; no DOI or acceptance is asserted.
