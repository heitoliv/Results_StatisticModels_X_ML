# Catálogo dos artefatos da baseline

Os arquivos ficam agrupados por **experimento**. Dentro de cada execução, a
hierarquia existente identifica base, escalador e semente quando aplicável.
[`artifact_manifest.json`](artifact_manifest.json) é o índice legível por máquina:
os caminhos e padrões nele são relativos a este diretório.

| Experimento | Diretório | Protocolo e evidências | Métricas e previsões |
|---|---|---|---|
| Baseline original | `raw/`, `minmax/`, `standard/` e arquivos na raiz | Configuração em `src/config.py` | `baseline_all_results.csv`, `baseline_all_predictions.csv`, `*/ETTh*/baseline_results.csv` e `*/ETTh*/*_predictions.csv` |
| GRU 512, cinco sementes | [`gru_512_five_seeds/`](gru_512_five_seeds/) | `protocol.json`, `complete.json` | `summary.csv`, métricas e previsões por semente |
| LSTM, escalador escolhido por validação | [`lstm_five_seeds_validation_selected/`](lstm_five_seeds_validation_selected/) | `environment.json`, `ETTh*_selection.json` | `summary.csv`, métricas e previsões por semente |
| Reexecução no ambiente GENNAS, 27/11/2026 | [`reexecution_gennas_environment_20261127/`](reexecution_gennas_environment_20261127/) | `protocol.json`, `environment.json`, `complete.json`, auditorias e locks | `summary.csv`, métricas e previsões por modelo, base, escalador e semente |
| GRU 512 sem dropout, 30/11/2026 | [`gru_512_no_dropout_20261130/`](gru_512_no_dropout_20261130/) | `protocol.json`, `environment.json`, `complete.json` e auditoria | `summary.csv`, métricas e previsões por base e semente |

## Como localizar um arquivo

- **Manifestos e verificações:** `protocol.json` descreve o protocolo;
  `complete.json` registra a conclusão e, nas duas execuções recentes, os SHA-256
  dos artefatos. Os arquivos `*_audit.json` guardam as verificações.
- **Configurações e ambiente:** `environment.json`, `model_config.json`,
  `flake.nix`, `flake.lock`, `pyproject.toml`, `uv.lock` e
  `installed_packages.txt` acompanham a execução a que pertencem.
- **Métricas:** `summary.csv`, `*_individual.csv`, `baseline_results.csv` e
  `validation.json`/`test.json` detalham resultados agregados ou por semente.
- **Previsões:** `*_predictions.csv` ficam junto da base, do escalador e da
  semente correspondentes; `baseline_all_predictions.csv` reúne a baseline
  original.
- **Modelos e históricos:** `model.keras`, `*_model.keras`, `*_model.pkl` e
  `history.csv`/`*_training_history.csv` ficam junto das previsões associadas.
- **Gráficos e logs:** `plots/` contém gráficos da baseline original; logs
  específicos ficam nos diretórios das respectivas execuções quando disponíveis.

Os caminhos dos arquivos usados pelos scripts foram preservados. A reexecução
de 27/11/2026 tem seu log em `reexecution_gennas_environment_20261127/run.log`.
