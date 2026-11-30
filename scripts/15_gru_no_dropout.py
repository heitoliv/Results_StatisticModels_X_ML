"""Reexecuta somente a GRU 512 sem dropout em ETTh1 e ETTh2.

Mantém os dados e o orçamento da reexecução anterior; cada semente usa processo
novo. Os testes só são lidos depois de completar as cinco validações da base.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
previous_runner = importlib.import_module("scripts.13_reexecute_gennas_environment")
SEEDS = (42, 43, 44, 45, 46)
DATASETS = ("ETTh1", "ETTh2")
PROTOCOL = dict(units=512, dropout=0.0, parameters=800769, epochs=16,
                batch_size=128, patience=3, scaler="standard", lookback=24,
                horizon=1, shuffle=False, optimizer="adam", loss="mse")


def seed_directory(output: Path, dataset: str, seed: int) -> Path:
    return output / dataset / f"seed_{seed}"


def predict_and_score(model, dataset: str, seed: int, split: str, output: Path, base: dict):
    import numpy as np
    import pandas as pd
    from src.config import build_config
    from src.metrics import calculate_metrics
    from src.preprocessing import inverse_transform_target

    X, y, dates, scaler = previous_runner.load_inputs(dataset, "standard", split)
    pred_scaled = model.predict(X, batch_size=PROTOCOL["batch_size"], verbose=0).reshape(-1)
    config = build_config()
    true = inverse_transform_target(y, scaler, config.features, config.target)
    pred = inverse_transform_target(pred_scaled, scaler, config.features, config.target)
    if not np.isfinite(pred).all():
        raise RuntimeError(f"Previsões inválidas: {dataset}/{seed}/{split}")
    directory = seed_directory(output, dataset, seed)
    pd.DataFrame(dict(date=dates, y_true=true, y_pred=pred,
                      y_true_scaled=y, y_pred_scaled=pred_scaled)).to_csv(
                          directory / f"{split}_predictions.csv", index=False)
    row = dict(base, split=split, **calculate_metrics(true, pred))
    previous_runner.write_json(directory / f"{split}.json", row)
    print(f"{dataset} seed={seed} {split} RMSE={row['RMSE']:.6f}", flush=True)


def worker(args):
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    from src.models import build_gru

    if os.environ.get("PYTHONHASHSEED") != str(args.seed):
        raise RuntimeError("PYTHONHASHSEED deve ser definido antes do processo")
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.keras.utils.set_random_seed(args.seed)
    directory = seed_directory(args.output, args.dataset, args.seed)
    directory.mkdir(parents=True, exist_ok=True)
    if args.phase == "fit":
        X_train, y_train, _, _ = previous_runner.load_inputs(args.dataset, "standard", "train")
        X_val, y_val, _, _ = previous_runner.load_inputs(args.dataset, "standard", "validation")
        model = build_gru(24, 7, units=512, dropout=0.0)
        if model.count_params() != 800769 or [layer.__class__.__name__ for layer in model.layers] != ["GRU", "Dense"]:
            raise RuntimeError("A arquitetura esperada é GRU(512) -> Dense(1), sem dropout")
        callback = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", mode="min", patience=3, restore_best_weights=True)
        started = time.perf_counter()
        history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                            epochs=16, batch_size=128, shuffle=False,
                            callbacks=[callback], verbose=2)
        seconds = time.perf_counter() - started
        pd.DataFrame(history.history).to_csv(directory / "history.csv", index=False)
        model.save(directory / "model.keras")
        previous_runner.write_json(directory / "model_config.json", json.loads(model.to_json()))
        previous_runner.write_json(directory / "environment.json", previous_runner.runtime())
        base = dict(dataset=args.dataset, scaler="standard", seed=args.seed,
                    units=512, dropout=0.0, parameters=800769,
                    epochs=len(history.history["loss"]),
                    best_epoch=int(np.argmin(history.history["val_loss"])) + 1,
                    train_seconds=seconds)
        predict_and_score(model, args.dataset, args.seed, "validation", args.output, base)
    else:
        for seed in SEEDS:
            if not (seed_directory(args.output, args.dataset, seed) / "validation.json").exists():
                raise RuntimeError("Teste bloqueado até completar cinco validações")
        base = json.loads((directory / "validation.json").read_text())
        for key in ("MAE", "RMSE", "MAPE", "R2", "split"):
            base.pop(key)
        model = tf.keras.models.load_model(directory / "model.keras", compile=False)
        predict_and_score(model, args.dataset, args.seed, "test", args.output, base)


def run_worker(args, dataset: str, seed: int, phase: str):
    env = dict(os.environ, PYTHONHASHSEED=str(seed))
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--phase", phase,
                    "--output", str(args.output), "--dataset", dataset,
                    "--seed", str(seed)], env=env, check=True)


def verify(output: Path):
    import numpy as np
    import pandas as pd
    from src.metrics import calculate_metrics
    from src.preprocessing import inverse_transform_target
    from src.config import build_config

    rows = []
    persistence = {}
    for dataset in DATASETS:
        X_test, y_test, dates, scaler = previous_runner.load_inputs(dataset, "standard", "test")
        config = build_config()
        persistent = inverse_transform_target(X_test[:, -1, -1], scaler, config.features, config.target)
        truth = inverse_transform_target(y_test, scaler, config.features, config.target)
        persistence[dataset] = calculate_metrics(truth, persistent)["RMSE"]
        for seed in SEEDS:
            directory = seed_directory(output, dataset, seed)
            for split in ("validation", "test"):
                row = json.loads((directory / f"{split}.json").read_text())
                pred = pd.read_csv(directory / f"{split}_predictions.csv")
                metrics = calculate_metrics(pred.y_true, pred.y_pred)
                for key in ("RMSE", "MAE", "R2"):
                    np.testing.assert_allclose(row[key], metrics[key], rtol=1e-10, atol=1e-10)
                if split == "test":
                    np.testing.assert_array_equal(pred.date.astype(str), dates.astype(str))
                    np.testing.assert_allclose(pred.y_true, truth, rtol=1e-6, atol=2e-6)
                rows.append(row)
    frame = pd.DataFrame(rows)
    for split in ("validation", "test"):
        frame[frame.split == split].to_csv(output / f"{split}_individual.csv", index=False)
    summary = frame.groupby(["dataset", "split"]).agg(
        n=("seed", "size"), RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        R2_mean=("R2", "mean"), R2_std=("R2", "std")).reset_index()
    summary.to_csv(output / "summary.csv", index=False)
    old = pd.read_csv(ROOT / "data/baseline/reexecution_gennas_environment_20261127/test_individual.csv")
    old = old[old.model == "gru"]
    test = frame[frame.split == "test"]
    comparison = test.merge(old[["dataset", "seed", "RMSE", "best_epoch"]],
                            on=["dataset", "seed"], suffixes=("_new", "_old"))
    comparison["persistence_RMSE"] = comparison.dataset.map(persistence)
    comparison["delta_RMSE"] = comparison.RMSE_new - comparison.RMSE_old
    comparison["beats_persistence"] = comparison.RMSE_new < comparison.persistence_RMSE
    comparison[["dataset", "seed", "best_epoch_new", "best_epoch_old", "RMSE_old",
                "RMSE_new", "delta_RMSE", "persistence_RMSE", "beats_persistence"]].to_csv(
                    output / "seed_comparison.csv", index=False)
    previous_runner.write_json(output / "complete.json", dict(
        status="complete", seeds=SEEDS, datasets=DATASETS, fit_count=10,
        checks="20 prediction files rescored; test dates and targets aligned; persistence from last observed OT",
        persistence_RMSE=persistence,
        artifacts_sha256={str(path.relative_to(output)): previous_runner.digest(path)
                          for path in sorted(output.rglob("*")) if path.is_file()
                          and path.suffix in (".csv", ".json", ".keras")
                          and path.name != "complete.json"}))
    print(summary.to_string(index=False), flush=True)
    print(comparison[["dataset", "seed", "RMSE_old", "RMSE_new", "persistence_RMSE"]].to_string(index=False), flush=True)


def orchestrate(args):
    actual = previous_runner.runtime()
    references = previous_runner.audit_reference(args.gennas_root, actual)
    args.output.mkdir(parents=True, exist_ok=False)
    previous_runner.write_json(args.output / "environment.json", actual)
    previous_runner.write_json(args.output / "reference_environment_audit.json", references)
    paths = [Path(__file__), ROOT / "src/models.py", ROOT / "src/config.py",
             ROOT / "src/preprocessing.py", ROOT / "src/metrics.py"]
    paths += list((ROOT / "data/windows/standard").glob("ETTh*/*.npy"))
    paths += list((ROOT / "data/split").glob("ETTh*/*.csv"))
    previous_runner.write_json(args.output / "protocol.json", dict(
        seeds=SEEDS, datasets=DATASETS, **PROTOCOL,
        architecture="Input(24,7) -> GRU(512, reset_after=True) -> Dense(1, linear)",
        early_stopping="val_loss, patience=3, restore_best_weights=True",
        scaler_fit="train only", selection="best validation epoch per seed",
        test_access="after all five validations for each dataset",
        reference_environment="same GENNAS venv and Nix flake; no MPI search",
        reference_manifests=len(references),
        input_sha256={str(path.relative_to(ROOT)): previous_runner.digest(path)
                      for path in sorted(paths)}))
    for dataset in DATASETS:
        for seed in SEEDS:
            run_worker(args, dataset, seed, "fit")
        previous_runner.write_json(args.output / f"{dataset}_validation_complete.json",
                                   dict(dataset=dataset, seeds=SEEDS, selection="fixed architecture"))
        for seed in SEEDS:
            run_worker(args, dataset, seed, "test")
    verify(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gennas-root", type=Path,
                        default=Path("/home/caipira/GENNAS+MANGUE/Mangue_gENNAS_Backup"))
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/baseline/gru_512_no_dropout_20261130")
    parser.add_argument("--phase", choices=("run", "fit", "test", "verify"), default="run")
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.phase == "run":
        orchestrate(args)
    elif args.phase == "verify":
        verify(args.output)
    else:
        if args.dataset is None or args.seed is None:
            parser.error("fit/test requerem --dataset e --seed")
        worker(args)


if __name__ == "__main__":
    main()
