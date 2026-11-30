# GRU 512 sem dropout: ETTh1 e ETTh2

Execução de 30/11/2026 no ambiente local do GENNAS. A arquitetura fixa é
`Input(24,7) → GRU(512, reset_after=True) → Dense(1, linear)`, com 800.769
parâmetros e nenhuma camada Dropout. Cinco sementes (42–46) por base, em
processos separados; StandardScaler ajustado somente no treino; 16 épocas no
máximo, lote 128, Adam/MSE, `shuffle=False`, parada antecipada por `val_loss`
com paciência 3 e restauração dos melhores pesos. As cinco validações foram
concluídas antes de testar cada base.

## RMSE na escala original de OT

| Base | Validação, média ± DP | Teste, média ± DP | Persistência no teste |
|---|---:|---:|---:|
| ETTh1 | 0,644046 ± 0,035217 | 0,756592 ± 0,022756 | 0,654184 |
| ETTh2 | 0,889299 ± 0,185081 | 1,459579 ± 0,540411 | 1,331231 |

## Sementes no teste

| Base | Semente | GRU anterior com dropout | GRU sem dropout |
|---|---:|---:|---:|
| ETTh1 | 42 | 0,737212 | 0,771061 |
| ETTh1 | 43 | 0,701865 | 0,749809 |
| ETTh1 | 44 | 0,709049 | 0,721666 |
| ETTh1 | 45 | 0,695287 | 0,759601 |
| ETTh1 | 46 | 0,776627 | 0,780824 |
| ETTh2 | 42 | 2,170342 | 2,413045 |
| ETTh2 | 43 | 1,301211 | 1,102359 |
| ETTh2 | 44 | 1,222766 | 1,353752 |
| ETTh2 | 45 | 1,241180 | 1,211339 |
| ETTh2 | 46 | 1,638756 | 1,217399 |

Na semente 42 de ETTh2, o viés médio (`y_pred - y_true`) foi +0,327 na
validação e +1,876 no teste. O melhor ponto foi a época 6, com RMSE de
validação 1,030105. Isso sugere dificuldade de generalização para o período
de teste, sem evidenciar por si só falha de otimização. A dispersão de teste
aumentou quando o dropout foi removido; três das cinco sementes da nova GRU
superaram a persistência em ETTh2, mas a média não.

`protocol.json` registra configuração, ambiente e hashes dos insumos.
`validation_individual.csv`, `test_individual.csv` e `summary.csv` contêm as
métricas; `seed_comparison.csv` contrasta cada semente com a referência anterior
e a persistência. Cada `seed_*` contém histórico, modelo e previsões.
`complete.json` só foi escrito após recalcular as métricas a partir das 20
previsões, conferir datas e alvos de teste e gerar hashes dos artefatos.
O runner é `scripts/15_gru_no_dropout.py`, chamado por
`scripts/reexecute_gru_no_dropout.sh`.
