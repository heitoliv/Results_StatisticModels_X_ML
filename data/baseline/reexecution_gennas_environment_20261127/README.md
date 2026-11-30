# Reexecução no ambiente GENNAS — 27/11/2026

Este diretório reúne os artefatos da reexecução de GRU e LSTM descrita no
[`README` principal](../../../README.md#reexecução-das-redes-no-ambiente-gennasmangue).
O [catálogo da baseline](../README.md) relaciona esta execução com as demais.

| Tipo | Arquivos |
|---|---|
| Manifestos e auditorias | `protocol.json`, `complete.json`, `independent_audit.json`, `reference_environment_audit.json`, `gru/ETTh*_selection.json`, `lstm/ETTh*_selection.json` |
| Ambiente e configuração | `environment.json`, `flake.nix`, `flake.lock`, `pyproject.toml`, `uv.lock`, `installed_packages.txt`, `gpu_hardware.csv`, `**/seed_*/environment.json` e `**/seed_*/model_config.json` |
| Métricas | `summary.csv`, `validation_individual.csv`, `test_individual.csv`, `previous_comparison.csv` e `**/seed_*/validation.json`/`test.json` |
| Previsões, modelos e históricos | `gru/<base>/standard/seed_<n>/` e `lstm/<base>/<escalador>/seed_<n>/` |
| Log | `run.log` |

Os caminhos registrados em `complete.json` são relativos a este diretório. A
estrutura dos resultados por semente foi mantida para preservar os hashes e as
referências dos scripts.

O `protocol.json` também registra o hash da versão de `src/models.py` usada em
27/11. Para executar novamente `scripts/14_audit_reexecution.py`, é necessário
usar essa versão histórica em uma cópia temporária do projeto: o arquivo atual
foi atualizado para a experiência da GRU sem dropout de 30/11.
