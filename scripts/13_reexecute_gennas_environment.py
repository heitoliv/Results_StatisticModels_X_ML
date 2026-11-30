"""Repete as referências fixas usando a instalação e o backend do GENNAS.

Executar por scripts/reexecute_gennas_environment.sh, dentro do flake original.
Cada ajuste usa processo novo; teste somente depois da seleção por validação.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SEEDS = (42, 43, 44, 45, 46)
DATASETS = ("ETTh1", "ETTh2")
ENV_KEYS = (
    "TF_USE_LEGACY_KERAS", "CUDA_VISIBLE_DEVICES", "TF_FORCE_GPU_ALLOW_GROWTH",
    "OMP_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS",
    "TF_ENABLE_ONEDNN_OPTS", "LD_LIBRARY_PATH", "CUDA_PATH", "CUDA_HOME",
    "PYTHONHASHSEED",
)
PROTOCOLS = {
    "gru": dict(units=512, dropout=0.2, epochs=16, batch_size=128, patience=3,
                scalers=["standard"], parameters=800769),
    "lstm": dict(units=64, dropout=0.2, epochs=100, batch_size=32, patience=10,
                 scalers=["minmax", "standard"], parameters=18497),
}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def runtime():
    import tensorflow as tf
    import tf_keras
    import numpy as np
    import pandas as pd
    import sklearn

    keras_module = tf.keras.layers.Layer.__module__
    if os.environ.get("TF_USE_LEGACY_KERAS") != "1" or not keras_module.startswith("tf_keras."):
        raise RuntimeError("Exigido TF_USE_LEGACY_KERAS=1 e backend tf_keras do GENNAS")
    return {
        "python": platform.python_version(), "executable": sys.executable,
        "prefix": sys.prefix, "tensorflow": tf.__version__, "keras": tf_keras.__version__,
        "keras_module": keras_module, "numpy": np.__version__,
        "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
        "os": dict(system=platform.system(), release=platform.release(), architecture=platform.machine()),
        "cpu_logical_count": os.cpu_count(),
        "cpu_model": next((line.split(":", 1)[1].strip() for line in
                           Path("/proc/cpuinfo").read_text().splitlines()
                           if line.startswith("model name")), None),
        "tensorflow_gpus": [device.name for device in tf.config.list_physical_devices("GPU")],
        "tensorflow_build": dict(tf.sysconfig.get_build_info()),
        "environment": {key: os.environ.get(key) for key in ENV_KEYS},
        "module_paths": {"tensorflow": tf.__file__, "tf_keras": tf_keras.__file__,
                         "numpy": np.__file__, "pandas": pd.__file__, "sklearn": sklearn.__file__},
    }


def audit_reference(gennas, actual):
    evidence = gennas / "entrega_tcc/projeto_atualizado/dados/evidencias_buscas"
    manifests = sorted(p for p in evidence.glob("*/manifest.json")
                       if "repro_4bfbc6e12e6c_20261125T193256Z__" in p.parent.name)
    if len(manifests) != 100:
        raise RuntimeError(f"Esperados 100 manifestos da bateria limpa; encontrados {len(manifests)}")
    records = []
    for path in manifests:
        doc = json.loads(path.read_text())
        env = doc["environment"]
        if doc["lifecycle"]["status"] != "completed":
            raise RuntimeError(f"Referência incompleta: {path}")
        expected = {key: value["version"] for key, value in env["dependencies"].items()
                    if key in ("tensorflow", "numpy", "pandas", "scikit-learn", "keras")}
        expected["python"] = env["python"]
        for key, value in expected.items():
            if actual[key] != value:
                raise RuntimeError(f"Ambiente divergente em {key}: {actual[key]} != {value}")
        if actual["os"] != env["os"]:
            raise RuntimeError(f"SO/arquitetura divergente: {actual['os']} != {env['os']}")
        if actual["cpu_logical_count"] != env["hardware"]["cpu"]["logical_count"]:
            raise RuntimeError("Quantidade de CPUs diferente do manifesto GENNAS")
        for item in doc["inputs"]:
            if item["role"] == "dataset":
                dataset = Path(item["path"]).name
                if digest(ROOT / "data/ETDataset-main/ETT-small" / dataset) != item["sha256"]:
                    raise RuntimeError(f"Dataset divergente: {dataset}")
        records.append(dict(path=str(path), sha256=digest(path), expected_versions=expected,
                            scope=env["scope"], mpi_size=env["mpi_size"]))
    # Usar a própria instalação, sem instalar ou atualizar pacotes.
    if Path(sys.prefix).resolve() != (gennas / ".venv").resolve():
        raise RuntimeError("O interpretador não pertence à .venv original do GENNAS")
    return records


def load_inputs(dataset, scaler_name, split):
    """Reajusta scaler no TRAIN e confere as janelas históricas sem pickle antigo."""
    import numpy as np
    import pandas as pd
    from src.config import build_config
    from src.preprocessing import create_scaler

    config = build_config()
    columns = list(config.features)
    train = pd.read_csv(config.split_dir / dataset / "train.csv")
    scaler = create_scaler(scaler_name)
    scaler.fit(train[columns])
    directory = config.windows_dir / scaler_name / dataset
    X = np.load(directory / f"X_{split}.npy", allow_pickle=False)
    y = np.load(directory / f"y_{split}.npy", allow_pickle=False)
    timestamps = np.load(directory / f"{split}_timestamps.npy", allow_pickle=False)
    frames = [train]
    if split in ("validation", "test"):
        frames.append(pd.read_csv(config.split_dir / dataset / "validation.csv"))
    if split == "test":
        frames.append(pd.read_csv(config.split_dir / dataset / "test.csv"))
    full = pd.concat(frames, ignore_index=True)
    values = scaler.transform(full[columns]).astype(np.float32)
    start = config.lookback if split == "train" else sum(len(f) for f in frames[:-1])
    indices = np.arange(start, len(full))
    expected_X = values[indices[:, None] - config.lookback + np.arange(config.lookback)]
    expected_y = values[indices, columns.index(config.target)]
    np.testing.assert_allclose(X, expected_X, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(y, expected_y, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(timestamps, full[config.datetime_column].astype(str).to_numpy()[indices])
    if X.shape != (len(y), 24, 7) or not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise RuntimeError(f"Janelas inválidas: {dataset}/{scaler_name}/{split}")
    return X, y, timestamps, scaler


def evaluate(model, dataset, scaler_name, split, directory, base):
    import numpy as np
    import pandas as pd
    from src.config import build_config
    from src.metrics import calculate_metrics
    from src.preprocessing import inverse_transform_target

    config = build_config()
    X, y, timestamps, scaler = load_inputs(dataset, scaler_name, split)
    pred = model.predict(X, batch_size=PROTOCOLS[base["model"]]["batch_size"], verbose=0).reshape(-1)
    true_original = inverse_transform_target(y, scaler, config.features, config.target)
    pred_original = inverse_transform_target(pred, scaler, config.features, config.target)
    if not np.isfinite(pred_original).all():
        raise RuntimeError("Previsões não finitas")
    pd.DataFrame(dict(date=timestamps, y_true=true_original, y_pred=pred_original,
                      y_true_scaled=y, y_pred_scaled=pred)).to_csv(directory / f"{split}_predictions.csv", index=False)
    row = dict(base, split=split, **calculate_metrics(true_original, pred_original))
    write_json(directory / f"{split}.json", row)
    print(f"{base['model']} {dataset} {scaler_name} seed={base['seed']} {split} RMSE={row['RMSE']:.6f}", flush=True)
    return row


def worker(args):
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    from src.models import build_gru, build_lstm

    actual = runtime()
    audit = json.loads((args.output / "environment.json").read_text())
    for key in ("python", "tensorflow", "keras", "numpy", "pandas", "scikit-learn", "module_paths", "tensorflow_gpus"):
        if actual[key] != audit[key]:
            raise RuntimeError(f"Ambiente do subprocesso divergiu: {key}")
    if os.environ.get("PYTHONHASHSEED") != str(args.seed):
        raise RuntimeError("PYTHONHASHSEED deve ser definido antes da inicialização do processo")
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.keras.utils.set_random_seed(args.seed)
    directory = args.output / args.model / args.dataset / args.scaler / f"seed_{args.seed}"
    directory.mkdir(parents=True, exist_ok=True)
    protocol = PROTOCOLS[args.model]
    if args.phase == "fit":
        X_train, y_train, _, _ = load_inputs(args.dataset, args.scaler, "train")
        X_val, y_val, _, _ = load_inputs(args.dataset, args.scaler, "validation")
        builder = build_gru if args.model == "gru" else build_lstm
        model = builder(24, 7, units=protocol["units"], dropout=protocol["dropout"])
        if model.count_params() != protocol["parameters"]:
            raise RuntimeError(f"Número inesperado de parâmetros: {model.count_params()}")
        callback = tf.keras.callbacks.EarlyStopping(monitor="val_loss", mode="min",
                                                   patience=protocol["patience"], restore_best_weights=True)
        started = time.perf_counter()
        history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                            epochs=protocol["epochs"], batch_size=protocol["batch_size"],
                            shuffle=False, callbacks=[callback], verbose=2)
        seconds = time.perf_counter() - started
        pd.DataFrame(history.history).to_csv(directory / "history.csv", index=False)
        model.save(directory / "model.keras")
        write_json(directory / "model_config.json", json.loads(model.to_json()))
        base = dict(model=args.model, dataset=args.dataset, scaler=args.scaler, seed=args.seed,
                    units=protocol["units"], parameters=model.count_params(),
                    epochs=len(history.history["loss"]), best_epoch=int(np.argmin(history.history["val_loss"])) + 1,
                    train_seconds=seconds)
        evaluate(model, args.dataset, args.scaler, "validation", directory, base)
        write_json(directory / "environment.json", actual)
    else:
        selection = json.loads((args.output / args.model / f"{args.dataset}_selection.json").read_text())
        if selection["selected_scaler"] != args.scaler or selection["seeds"] != list(SEEDS):
            raise RuntimeError("Teste sem seleção por validação válida")
        # Exige as cinco validações de todos os escaladores antes de abrir teste.
        for scaler_name in protocol["scalers"]:
            for seed in SEEDS:
                if not (args.output / args.model / args.dataset / scaler_name / f"seed_{seed}" / "validation.json").exists():
                    raise RuntimeError("Validações incompletas antes de testar")
        base = json.loads((directory / "validation.json").read_text())
        for key in ("MAE", "RMSE", "MAPE", "R2", "split"):
            base.pop(key)
        model = tf.keras.models.load_model(directory / "model.keras", compile=False)
        evaluate(model, args.dataset, args.scaler, "test", directory, base)


def subprocess_worker(args, model, dataset, scaler, seed, phase):
    env = dict(os.environ, PYTHONHASHSEED=str(seed))
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--output", str(args.output),
                    "--phase", phase, "--model", model, "--dataset", dataset,
                    "--scaler", scaler, "--seed", str(seed)], env=env, check=True)


def verify_and_summarize(output):
    import numpy as np
    import pandas as pd
    from src.metrics import calculate_metrics

    validation, test = [], []
    for path in sorted(output.glob("*/*/*/seed_*/*ion.json")):
        validation.append(json.loads(path.read_text()))
    for path in sorted(output.glob("*/*/*/seed_*/test.json")):
        test.append(json.loads(path.read_text()))
    if len(validation) != 30 or len(test) != 20:
        raise RuntimeError(f"Execução incompleta: validação={len(validation)}, teste={len(test)}")
    for row in validation + test:
        directory = output / row["model"] / row["dataset"] / row["scaler"] / f"seed_{row['seed']}"
        pred = pd.read_csv(directory / f"{row['split']}_predictions.csv")
        metrics = calculate_metrics(pred.y_true, pred.y_pred)
        for key in ("RMSE", "MAE", "R2"):
            np.testing.assert_allclose(metrics[key], row[key], rtol=1e-10, atol=1e-10)
        if row["split"] == "test":
            raw = pd.read_csv(ROOT / "data/split" / row["dataset"] / "test.csv")
            np.testing.assert_array_equal(pred.date.astype(str), raw.date.astype(str))
            np.testing.assert_allclose(pred.y_true, raw.OT, rtol=1e-6, atol=2e-6)
    for name, rows in (("validation", validation), ("test", test)):
        pd.DataFrame(rows).to_csv(output / f"{name}_individual.csv", index=False)
    all_rows = pd.DataFrame(validation + test)
    summary = all_rows.groupby(["model", "dataset", "scaler", "split"]).agg(
        n=("seed", "size"), RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"), R2_mean=("R2", "mean"),
        R2_std=("R2", "std"), train_seconds_mean=("train_seconds", "mean")).reset_index()
    if not summary.n.eq(5).all():
        raise RuntimeError("Grupo sem cinco sementes")
    summary.to_csv(output / "summary.csv", index=False)
    comparison = []
    for model, previous in (("gru", "gru_512_five_seeds"), ("lstm", "lstm_five_seeds_validation_selected")):
        old = pd.read_csv(ROOT / "data/baseline" / previous / "test_individual.csv")
        for dataset in DATASETS:
            before = old[old.dataset == dataset]
            after = pd.DataFrame(test)
            after = after[(after.model == model) & (after.dataset == dataset)]
            comparison.append(dict(model=model, dataset=dataset, old_scaler=before.scaler.iloc[0],
                                   new_scaler=after.scaler.iloc[0], old_RMSE_mean=before.RMSE.mean(),
                                   new_RMSE_mean=after.RMSE.mean(), new_RMSE_std=after.RMSE.std(),
                                   delta_RMSE=after.RMSE.mean() - before.RMSE.mean()))
    pd.DataFrame(comparison).to_csv(output / "previous_comparison.csv", index=False)
    artifacts = {str(p.relative_to(output)): digest(p) for p in sorted(output.rglob("*"))
                 if p.is_file() and p.suffix in (".json", ".csv", ".keras") and p.name != "complete.json"}
    write_json(output / "complete.json", dict(status="complete", ended_at=utc_now(),
               seeds=SEEDS, datasets=DATASETS, fit_count=30, validation_rows=len(validation),
               test_rows=len(test), checks="metrics recomputed; test timestamps/targets aligned; 5 seeds/group",
               artifacts_sha256=artifacts))
    print(summary[summary.split == "test"].to_string(index=False), flush=True)


def orchestrate(args):
    actual = runtime()
    references = audit_reference(args.gennas_root, actual)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "environment.json", actual)
    write_json(args.output / "reference_environment_audit.json", references)
    packages = sorted({(d.metadata["Name"], d.version) for d in importlib.metadata.distributions()})
    (args.output / "installed_packages.txt").write_text("".join(f"{name}=={version}\n" for name, version in packages))
    for filename in ("flake.nix", "flake.lock", "uv.lock", "pyproject.toml"):
        (args.output / filename).write_bytes((args.gennas_root / filename).read_bytes())
    input_paths = list((ROOT / "data/windows").glob("*/*/*.npy"))
    input_paths += list((ROOT / "data/split").glob("*/*.csv"))
    input_paths += [ROOT / "data/ETDataset-main/ETT-small" / f"{dataset}.csv" for dataset in DATASETS]
    input_paths += [Path(__file__), ROOT / "src/models.py", ROOT / "src/config.py", ROOT / "src/preprocessing.py",
                    ROOT / "src/metrics.py", ROOT / "scripts/reexecute_gennas_environment.sh"]
    write_json(args.output / "protocol.json", dict(
        started_at=utc_now(), seeds=SEEDS, datasets=DATASETS, models=PROTOCOLS,
        features=["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"],
        lookback=24, horizon=1, split_ratios=[0.7, 0.1, 0.2], shuffle=False,
        optimizer="Adam backend defaults", loss="mse", early_stopping_monitor="val_loss",
        restore_best_weights=True, scaler_fit="TRAIN only; historical arrays checked against raw splits",
        lstm_selection="lowest mean original-scale validation RMSE over 5 seeds; selection saved before test",
        gru_selection="standard fixed a priori; 512 units fixed; epoch selected by validation loss",
        test_access="only after all candidate validations and persisted selection per model/dataset",
        timing_scope="model.fit only; single process per fit; no MPI evolution",
        environment_scope="same local GENNAS .venv, Nix flake/lock, tf_keras backend and MPI worker thread/oneDNN settings",
        limitations=["GENNAS manifests describe coordinator; historical worker GPU state not recorded",
                     "fixed models have no MPI search; matching software does not equal matching total computation",
                     "Keras 3 historical baselines moved to tf_keras to match GENNAS; numeric differences expected"],
        input_sha256={str(p.relative_to(ROOT)): digest(p) for p in sorted(input_paths)},
    ))
    print(f"Ambiente conferido contra {len(references)} manifestos GENNAS; saída: {args.output}", flush=True)
    for model, protocol in PROTOCOLS.items():
        for dataset in DATASETS:
            for scaler in protocol["scalers"]:
                for seed in SEEDS:
                    subprocess_worker(args, model, dataset, scaler, seed, "fit")
            means = {}
            for scaler in protocol["scalers"]:
                rows = [json.loads((args.output / model / dataset / scaler / f"seed_{s}" / "validation.json").read_text())
                        for s in SEEDS]
                means[scaler] = sum(row["RMSE"] for row in rows) / len(rows)
            selected = min(means, key=means.get)
            write_json(args.output / model / f"{dataset}_selection.json", dict(
                dataset=dataset, selected_scaler=selected, seeds=SEEDS,
                selection_metric="mean validation RMSE on original OT scale" if model == "lstm" else "fixed standard",
                validation_mean_rmse=means, selected_at=utc_now()))
            print(f"{model} {dataset}: selected {selected} before test access", flush=True)
            for seed in SEEDS:
                subprocess_worker(args, model, dataset, selected, seed, "test")
    verify_and_summarize(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gennas-root", type=Path, default=Path("/home/caipira/GENNAS+MANGUE/Mangue_gENNAS_Backup"))
    parser.add_argument("--output", type=Path, default=ROOT / "data/baseline/reexecution_gennas_environment_20261127")
    parser.add_argument("--phase", choices=("run", "fit", "test", "verify"), default="run")
    parser.add_argument("--model", choices=tuple(PROTOCOLS))
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--scaler", choices=("minmax", "standard"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.phase == "run":
        orchestrate(args)
    elif args.phase == "verify":
        verify_and_summarize(args.output)
    else:
        worker(args)


if __name__ == "__main__":
    main()
