# Summary

This repository contains the code and data processing pipeline required to reproduce the results presented in our paper, **"Transferable User-Conditioned Relational POI Representation for Cross-City Human Mobility Prediction"**, submitted to CIKM 2026.

The following sections describe how to download the dataset, preprocess the data, train the model, and reproduce the evaluation results.

## Requirements

* Python 3.10 or later
* Main packages: `torch`, `numpy`, `pandas`, `scipy`, `pytz`, `pyyaml`
* A CUDA-enabled GPU is recommended for training and evaluation

Install the required Python packages using:

```bash
pip install -r requirements.txt
```

## 1. Download Massive-STEPS

Download the Massive-STEPS dataset from Hugging Face using the following commands:

```bash
chmod +x download_massive_steps.sh
./download_massive_steps.sh ./Massive-STEPS
```

Expected directory structure:

```text
Massive-STEPS/
  mapping.csv
  data/
    <city>_checkins_train.csv
    <city>_checkins_validation.csv
    <city>_checkins_test.csv
```

## 2. Preprocess Massive-STEPS

Run the following command to preprocess the dataset:

```bash
python3 preprocess_massive_steps.py \
  --all \
  --massive_steps_path ./Massive-STEPS \
  --traj_out_root ./traj_dataset \
  --location_feature_root ./location_feature \
  --reference_location_feature_root ./location_feature
```

This command generates the following files:

```text
./traj_dataset/massive_steps/
  train/<city>_train.txt
  val/<city>_val.txt
  test/<city>_test.txt

./location_feature/
  cat_vocab.json
  <city>_poi_feat_df.pkl
```

If you use different output directories, update `paths.traj_root` and `paths.poi_dir` in the configuration files accordingly.

## 3. Build Cache

Generate the cache files required for training and evaluation:

```bash
python3 build_cache.py --config config.yaml --splits train val test
```

The following cache files will be created under `paths.cache_dir`:

* `poi_connection_<city>.pt`
* `neigh_<split>_<city>.pt`
* `candidate_neigh_<split>_<city>.pt`
* `candidate_nrst_<split>_<city>.pt`
* `feat_poihist_<split>_<city>.pt`

If you modify the parameter `T: 256` in `config.yaml`, the cache must be rebuilt.

## 4. Train the Model

```bash
python3 train_predict.py --config config.yaml
```

Training outputs are saved to `paths.work_dir`, including:

* `val_metrics_predict.csv`
* `models/model_predict_top1_<epoch>.pt`
* `models/model_predict_top5_<epoch>.pt`
* `models/model_predict_<city>_top1_<epoch>.pt`

## 5. Test Evaluation

Run the following command to evaluate a trained model on the test set:

```bash
python3 test_predict.py --config config.yaml
```

Generated outputs:

* `paths.work_dir/test_metrics_predict.csv`
* `paths.work_dir/test_predictions_detail.csv`

Example batch evaluation:

```bash
python3 test_predict.py --config batch/config/1.yaml --batch ./batch
```

## 6. Zero-Shot Evaluation

Use `config_zeroshot.yaml` for zero-shot evaluation.

### Requirements

* Zero-shot checkpoints must be located in `./test_zeroshot/models/`
* Evaluation results will be written to `./test_zeroshot/`
* `model.use_neighbor` must remain set to `0`
* `candidate_nrst_test_<city>.pt` must already exist

Run:

```bash
python3 test_zeroshot.py --config config_zeroshot.yaml
```

By default, `config_zeroshot.yaml` uses the following paths:

* `paths.traj_root: ./traj_dataset/massive_steps`
* `paths.poi_dir: ./location_feature`

Update these paths if your preprocessed data is stored in a different location.

## Batch Scripts

To train and evaluate all batch configurations, run:

```bash
bash batch_train_test.sh
```

This script executes `train_predict.py` and `test_predict.py` for all configuration files under `./batch/config/`.

The corresponding outputs are written to the `./batch` directory.
