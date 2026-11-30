"""Auditoria independente, sem carregar redes nem depender de TensorFlow."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SEEDS = {42, 43, 44, 45, 46}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def close(actual, expected, message, rel=1e-9, absolute=1e-9):
    require(math.isclose(actual, expected, rel_tol=rel, abs_tol=absolute),
            f"{message}: {actual} != {expected}")


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def architecture(path):
    with zipfile.ZipFile(path) as archive:
        config = json.loads(archive.read("config.json"))
        metadata = json.loads(archive.read("metadata.json"))
    result = []
    keys = ("units", "activation", "recurrent_activation", "use_bias", "return_sequences",
            "return_state", "go_backwards", "stateful", "unroll", "dropout", "recurrent_dropout",
            "unit_forget_bias", "reset_after", "rate", "noise_shape", "kernel_regularizer",
            "recurrent_regularizer", "bias_regularizer", "activity_regularizer")
    for layer in config["config"]["layers"]:
        lc = layer["config"]
        if layer["class_name"] == "InputLayer":
            result.append(("InputLayer", lc.get("batch_shape", lc.get("batch_input_shape"))))
        else:
            # Keras 3 omite alguns campos cujo default é None (por exemplo,
            # activity_regularizer da Dense); tf_keras os serializa explicitamente.
            result.append((layer["class_name"], {key: lc.get(key) for key in keys}))
    return result, metadata["keras_version"]


def audit(output):
    complete = json.loads((output / "complete.json").read_text())
    require(complete["status"] == "complete", "Execução incompleta")
    for name, expected in complete["artifacts_sha256"].items():
        require(sha256(output / name) == expected, f"Artefato alterado: {name}")
    protocol = json.loads((output / "protocol.json").read_text())
    for name, expected in protocol["input_sha256"].items():
        require(sha256(ROOT / name) == expected, f"Entrada alterada durante a execução: {name}")
    environment = json.loads((output / "environment.json").read_text())
    references = json.loads((output / "reference_environment_audit.json").read_text())
    require(len(references) == 100, "Referência sem os 100 manifestos")
    packages = dict(line.split("==", 1) for line in (output / "installed_packages.txt").read_text().splitlines())
    packages = {name.lower().replace("_", "-"): version for name, version in packages.items()}
    lock = tomllib.loads((output / "uv.lock").read_text())
    checked_packages = {}
    for name in ("numpy", "pandas", "scikit-learn", "tensorflow", "tf-keras", "keras", "scipy", "joblib"):
        expected = next(p["version"] for p in lock["package"] if p["name"] == name)
        require(packages[name] == expected, f"Pacote diferente do uv.lock GENNAS: {name}")
        checked_packages[name] = expected
    validation = read_csv(output / "validation_individual.csv")
    test = read_csv(output / "test_individual.csv")
    require(len(validation) == 30 and len(test) == 20, "Contagens de validação/teste incorretas")
    for row in validation + test:
        directory = output / row["model"] / row["dataset"] / row["scaler"] / f"seed_{row['seed']}"
        predictions = read_csv(directory / f"{row['split']}_predictions.csv")
        true = [float(r["y_true"]) for r in predictions]
        pred = [float(r["y_pred"]) for r in predictions]
        mse = statistics.mean((a - b)**2 for a, b in zip(true, pred))
        mae = statistics.mean(abs(a - b) for a, b in zip(true, pred))
        mean_true = statistics.mean(true)
        r2 = 1 - sum((a - b)**2 for a, b in zip(true, pred)) / sum((a - mean_true)**2 for a in true)
        for name, actual in (("RMSE", math.sqrt(mse)), ("MAE", mae), ("R2", r2)):
            close(actual, float(row[name]), f"Métrica divergente em {directory}/{row['split']}/{name}")
    for row in read_csv(output / "summary.csv"):
        members = [r for r in validation + test if all(r[k] == row[k] for k in ("model", "dataset", "scaler", "split"))]
        require(len(members) == 5, "Resumo sem cinco sementes")
        for name in ("RMSE", "MAE", "R2"):
            values = [float(r[name]) for r in members]
            close(statistics.mean(values), float(row[f"{name}_mean"]), f"Média divergente em {name}")
            close(statistics.stdev(values), float(row[f"{name}_std"]), f"DP amostral divergente em {name}")
    checked = []
    for model in ("gru", "lstm"):
        scalers = ("standard",) if model == "gru" else ("minmax", "standard")
        for dataset in ("ETTh1", "ETTh2"):
            selection_path = output / model / f"{dataset}_selection.json"
            selection = json.loads(selection_path.read_text())
            means = {}
            for scaler in scalers:
                rows = [r for r in validation if (r["model"], r["dataset"], r["scaler"]) == (model, dataset, scaler)]
                require(len(rows) == 5 and {int(r["seed"]) for r in rows} == SEEDS,
                        f"Grupo inválido: {model}/{dataset}/{scaler}")
                means[scaler] = statistics.mean(float(r["RMSE"]) for r in rows)
                close(means[scaler], selection["validation_mean_rmse"][scaler], "Média da seleção")
                for row in rows:
                    directory = output / model / dataset / scaler / f"seed_{row['seed']}"
                    worker_env = json.loads((directory / "environment.json").read_text())
                    for key in ("python", "tensorflow", "keras", "keras_module", "numpy", "pandas",
                                "scikit-learn", "module_paths", "tensorflow_gpus", "os", "cpu_model"):
                        require(worker_env[key] == environment[key], f"Ambiente divergente: {directory}/{key}")
                    for key, value in environment["environment"].items():
                        expected_value = str(row["seed"]) if key == "PYTHONHASHSEED" else value
                        require(worker_env["environment"][key] == expected_value,
                                f"Variável de ambiente divergente: {directory}/{key}")
                    predictions = read_csv(directory / "validation_predictions.csv")
                    history = read_csv(directory / "history.csv")
                    best_loss = min(float(r["val_loss"]) for r in history)
                    restored_mse = statistics.mean((float(r["y_true_scaled"]) - float(r["y_pred_scaled"]))**2
                                                   for r in predictions)
                    close(restored_mse, best_loss, "Melhores pesos não restaurados", rel=1e-5, absolute=1e-8)
                    old_model = (ROOT / "data/baseline/gru_512_five_seeds" / dataset /
                                 f"seed_{row['seed']}" / "model.keras") if model == "gru" else (
                                 ROOT / "data/baseline/lstm_five_seeds_validation_selected" / dataset /
                                 scaler / f"seed_{row['seed']}" / "model.keras")
                    old_arch, old_backend = architecture(old_model)
                    new_arch, new_backend = architecture(directory / "model.keras")
                    require(old_arch == new_arch, f"Arquitetura alterada: {directory}")
                    require(new_backend == "2.21.0", f"Backend inesperado: {new_backend}")
                    checked.append(dict(model=model, dataset=dataset, scaler=scaler, seed=int(row["seed"]),
                                        architecture_matches_history=True, old_keras=old_backend, new_keras=new_backend,
                                        best_validation_loss=best_loss, restored_validation_mse=restored_mse))
            chosen = min(means, key=means.get)
            require(selection["selected_scaler"] == chosen, "Seleção não corresponde à validação")
            rows = [r for r in test if (r["model"], r["dataset"]) == (model, dataset)]
            require(len(rows) == 5 and {int(r["seed"]) for r in rows} == SEEDS,
                    f"Grupo de teste inválido: {model}/{dataset}")
            require({r["scaler"] for r in rows} == {chosen}, "Teste do escalador rejeitado")
            for scaler in scalers:
                for seed in SEEDS:
                    directory = output / model / dataset / scaler / f"seed_{seed}"
                    test_path = directory / "test.json"
                    if scaler == chosen:
                        require(test_path.stat().st_mtime >= selection_path.stat().st_mtime,
                                "Teste anterior ao registro da seleção")
                    else:
                        require(not test_path.exists() and not (directory / "test_predictions.csv").exists(),
                                "Escalador rejeitado foi avaliado no teste")
    result = dict(status="passed", audit_script_sha256=sha256(Path(__file__)),
                  input_hashes_checked=len(protocol["input_sha256"]),
                  artifact_hashes_checked=len(complete["artifacts_sha256"]),
                  fits_checked=len(checked), validation_rows=30, test_rows=20,
                  reference_manifests=100, installed_packages_match_gennas_lock=checked_packages,
                  checks=["exact seed sets", "unchanged inputs", "artifact integrity", "historical architectures",
                          "legacy Keras version", "uniform worker environment", "GENNAS dependency lock",
                          "independent RMSE/MAE/R2 recomputation", "sample standard deviations",
                          "best weights restored", "validation-based scaler selection",
                          "test persisted after selection", "no test for rejected scalers"],
                  fits=checked)
    (output / "independent_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Auditoria independente passou: {len(checked)} ajustes e 20 avaliações de teste.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?",
                        default=ROOT / "data/baseline/reexecution_gennas_environment_20261127")
    audit(parser.parse_args().output)
