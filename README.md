# MOXEL_organize: Massive-STEPS Guide

Run all commands from `MOXEL/MOXEL_organize` unless noted otherwise.

## Requirements

- Python 3.10+
- Main packages: `torch`, `numpy`, `pandas`, `scipy`, `pytz`, `pyyaml`
- CUDA is recommended for training and evaluation

Expected Massive-STEPS layout:

```text
Massive-STEPS/
  mapping.csv
  data/
    <city>/
      <city>_checkins_train.csv
      <city>_checkins_validation.csv
      <city>_checkins_test.csv
```

## 1. Preprocess Massive-STEPS

Recommended command:

```bash
python3 preprocess_massive_steps.py \
  --all \
  --massive_steps_path ../Massive-STEPS \
  --traj_out_root ./traj_dataset \
  --location_feature_root ./location_feature \
  --reference_location_feature_root ./location_feature
```

This creates:

```text
../traj_dataset/massive_steps/
  train/<city>_train.txt
  val/<city>_val.txt
  test/<city>_test.txt

../location_feature/
  cat_vocab.json
  <city>_poi_feat_df.pkl
```

If you use different output paths, update `paths.traj_root` and `paths.poi_dir` in the config files.

## 2. Build Cache

```bash
python3 build_cache.py --config config.yaml --splits train val test
```

Main cache files under `paths.cache_dir`:

- `poi_connection_<city>.pt`
- `neigh_<split>_<city>.pt`
- `candidate_neigh_<split>_<city>.pt`
- `candidate_nrst_<split>_<city>.pt`
- `feat_poihist_<split>_<city>.pt`

Rebuild cache if you change settings such as cities, POI features, or cache path.

## 3. Train

```bash
python3 train_predict.py --config config.yaml
```

Outputs go to `paths.work_dir`, including:

- `val_metrics_predict.csv`
- `models/model_predict_top1_<epoch>.pt`
- `models/model_predict_top5_<epoch>.pt`
- `models/model_predict_<city>_top1_<epoch>.pt`

Batch example:

```bash
python3 train_predict.py --config batch/config/1.yaml --batch ./batch
```

## 4. Test Evaluation

```bash
python3 test_predict.py --config config.yaml
```

Outputs:

- `paths.work_dir/test_metrics_predict.csv`
- `paths.work_dir/test_predictions_detail.csv`

Batch example:

```bash
python3 test_predict.py --config batch/config/1.yaml --batch ./batch
```

## 5. Zero-Shot Evaluation

Use `config_zeroshot.yaml`.

Requirements:

- Zero-shot checkpoints must be in `./test_zeroshot/models/`
- Results are written to `./test_zeroshot/`
- `model.use_neighbor` must stay `0`
- `candidate_nrst_test_<city>.pt` must already exist

Run:

```bash
python3 test_zeroshot.py --config config_zeroshot.yaml
```

Current `config_zeroshot.yaml` points to:

- `paths.traj_root: ../traj_dataset2/massive_steps`
- `paths.poi_dir: ../location_feature2`

Update these paths if your preprocessed data is stored elsewhere.

## Batch Scripts

Train and test all batch configs:

```bash
bash batch_train_test.sh
```

Pipeline helper:

```bash
bash batch_pipeline.sh
```

## Quick Start

```bash
python3 preprocess_massive_steps.py \
  --all \
  --massive_steps_path ../Massive-STEPS \
  --traj_out_root ../traj_dataset \
  --location_feature_root ../location_feature \
  --reference_location_feature_root ../location_feature

python3 build_cache.py --config config.yaml --splits train val test
python3 train_predict.py --config config.yaml
python3 test_predict.py --config config.yaml
python3 test_zeroshot.py --config config_zeroshot.yaml
```
