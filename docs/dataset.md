# Dataset

The locally assembled `ETV-Bench-dataset-v1.0` has `synthetic/images/<subtype>/<split>/<image_id>.png`, `synthetic/metadata_dev.jsonl`, `synthetic/metadata_test.jsonl`, `real_world/images/<case_id>/S0.png` through `S3.png`, `real_world/metadata_real.jsonl`, and `DATA_CARD.md`. Synthetic JSONL has one row per image (576 dev, 1,728 test); real-world JSONL has 90 case rows with four paths each. Paths are relative to their respective synthetic or real_world directory. Original embedded provenance paths can reference files not included. The locally packaged dataset contains PNG, not SVG or separate manifest files.

`docs/dataset_sha256.csv` inventories 2,668 local files totaling 158,764,300 bytes; this is the local dataset, not an independently verified OneDrive download. Run `python -m evaluation.verify_dataset <dataset-root>`. It checks listed files, not extra files.
