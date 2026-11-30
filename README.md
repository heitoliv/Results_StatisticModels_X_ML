# Baseline refatorado — ETTh1 / ETTh2

## Pipeline

```text
01_collect_inspect.py
        ↓
02_statistical_analysis.py
        ↓
03_data_split.py
        ↓
04_preprocess.py
        ├── MinMax
        └── Standard
        ↓
05_windows.py
        ↓
06_baseline.py
        ├── MLP / LSTM
        └── ARIMA / ARIMAX / SARIMA / SARIMAX
        ↓
07_compare_results.py
```

## Estrutura de saída

```text
data/
├── ETDataset-main/ETT-small/   # dados brutos: ETTh1.csv e ETTh2.csv
├── split/
│   ├── ETTh1/
│   └── ETTh2/
├── processed/
│   ├── minmax/
│   │   ├── ETTh1/
│   │   └── ETTh2/
│   └── standard/
│       ├── ETTh1/
│       └── ETTh2/
├── windows/
│   ├── minmax/
│   └── standard/
├── statistics/
└── baseline/
    ├── <scaler>/<dataset>/     # modelos, previsões e métricas individuais
    ├── baseline_all_results.csv
    ├── baseline_scaler_comparison_test.csv
    ├── preprocessing_comparison_test.csv
    └── plots/
```

## Regras metodológicas

- Split cronológico: 70% / 10% / 20%.
- Scaler ajustado exclusivamente no TRAIN.
- Validation e Test recebem somente `transform`.
- OT permanece em `features` para representar seu histórico como entrada.
- `LOOKBACK=24`, `HORIZON=1`.
- Janelas são construídas na série concatenada e atribuídas ao split pelo timestamp do alvo. Isso permite que a primeira previsão de Validation/Test utilize histórico já observado do período anterior, sem usar futuro.
- Métricas principais são calculadas também na escala original por meio de `inverse_transform` genérico, compatível com MinMaxScaler e StandardScaler.
- TEST não participa do treinamento da LSTM; é reservado para avaliação final.

## Métodos estatísticos incluídos

- estatística descritiva;
- ADF (Dickey-Fuller aumentado);
- KPSS;
- tendência linear;
- ACF e PACF;
- Ljung-Box;
- decomposição STL com sazonalidade diária (`period=24`).

Os testes estatísticos usados para decisões de modelagem são executados sobre TRAIN para evitar que informação do futuro influencie decisões do experimento.

## Organização sugerida

`01_eda.py` consolida a inspeção e os gráficos que antes estavam separados. No material original, a inspeção verificava dimensões, tipos, período, nulos, duplicidades e intervalos temporais; os gráficos percorriam as sete variáveis e salvavam uma imagem por série. O refatoramento mantém essas responsabilidades, mas as move para módulos reutilizáveis.

`04_preprocess.py` executa os dois pipelines de forma idêntica: `minmax` e `standard`. Cada scaler é ajustado separadamente e exclusivamente com TRAIN.

`05_windows.py` usa o timestamp do alvo para atribuir cada janela ao split. Assim, a primeira amostra da validação pode utilizar as 24 horas anteriores, mesmo que parte delas esteja no fim de TRAIN. Isso representa um cenário operacional de previsão e não utiliza qualquer valor futuro.

`06_baseline.py` executa o mesmo protocolo para MLP e LSTM em cada combinação `(dataset, scaler)`, salvando métricas normalizadas e, principalmente, métricas na escala original.

Além das redes, o mesmo script executa ARIMA, ARIMAX, SARIMA e SARIMAX. Os
modelos estatísticos são ajustados uma única vez por dataset, diretamente nos
splits brutos (sem MinMaxScaler ou StandardScaler). Os modelos exógenos usam
as seis variáveis diferentes de `OT` defasadas em uma
hora; assim, a previsão para um instante não consome covariáveis do futuro.
Todos fazem previsão recursiva de um passo à frente e atualizam o estado com o
valor observado anterior. As ordens padrão e o limite de iterações estão em
`src/config.py`. As ordens históricas são fixas; os diagnósticos ACF/PACF em
`data/statistics/` não documentam uma seleção sistemática dessas ordens.

Para reproduzir a ACF/PACF complementar da primeira diferença de `OT` usando
**somente TRAIN**, execute `python -m scripts.10_arima_order_diagnostics`. Os CSVs
ficam em `data/statistics/order_diagnostics_train/<dataset>/`. Essa análise é
posterior ao experimento histórico e não altera nem seleciona suas ordens.

A LSTM usa automaticamente a GPU detectada pelo TensorFlow. O script habilita
o crescimento gradual de memória (`memory growth`), para não reservar toda a
VRAM ao iniciar. MLP (scikit-learn) e os modelos ARIMA/SARIMA (statsmodels)
continuam sendo executados em CPU.

O diretório bruto esperado é `data/ETDataset-main/ETT-small/`, onde já estão
`ETTh1.csv` e `ETTh2.csv`.

## Execução

A partir da raiz do projeto refatorado:

```bash
python -m pip install -r requirements.txt
python -m scripts.01_eda
python -m scripts.02_statistical_analysis
python -m scripts.03_data_split
python -m scripts.04_preprocess
python -m scripts.05_windows
python -m scripts.06_baseline
python -m scripts.07_compare_results
```

`01_collect_inspect.py` é uma alternativa textual e rápida a `01_eda.py`; não
é necessário rodar os dois. As etapas 03--07 dependem das anteriores e devem
ser executadas nessa ordem. Para repetir apenas o treinamento depois de mudar
arquitetura ou ordens, basta executar `python -m scripts.06_baseline` e depois
`python -m scripts.07_compare_results` (desde que `data/windows/` já exista).

Após a etapa 06, use `data/baseline/baseline_all_results.csv` como tabela
completa e `data/baseline/plots/` para os gráficos. As métricas com sufixo
`_original` são as apropriadas para a comparação principal.

Após a etapa 07, `data/baseline/baseline_all_predictions.csv` reúne as
previsões de todos os modelos com os valores originais de `OT`. Os gráficos
`data/baseline/plots/predictions/` mostram, para cada modelo e partição,
o valor original versus a previsão ao longo do tempo.
Para TEST, há também arquivos com sufixo `_test_zoom.png`, ampliando os últimos
168 pontos (uma semana); altere `prediction_zoom_points` em `src/config.py`
caso deseje outra janela.

Se preferir executar somente um dataset/scaler, a configuração central em `src/config.py` é o ponto único a ser adaptado.

## Reavaliação corrigida da LSTM fixa

O experimento histórico de `06_baseline.py` usa apenas a semente 42 por combinação e
seus arquivos são preservados. Para repetir a LSTM com as cinco sementes 42–46 usadas
como sementes-base pelo GENNAS, execute, após as etapas 03–05:

```bash
python -m scripts.08_lstm_five_seeds
python -m scripts.09_plot_lstm_comparison
```

O novo script verifica que cada escalador salvo equivale a um ajuste exclusivo no
treinamento, preserva a arquitetura e os critérios de parada de `06_baseline.py` e
avalia ambos os escaladores em todas as cinco sementes na validação. Seleciona por
base o menor **RMSE médio de validação na escala original de OT**, registra a escolha
em `*_selection.json` e só então carrega o teste para avaliar as cinco redes do
escalador escolhido. Não usa o teste para escolher o escalador.

As saídas ficam em `data/baseline/lstm_five_seeds_validation_selected/`:
`validation_individual.csv`, `test_individual.csv`, `summary.csv` (desvio padrão
amostral), `gennas_comparison.csv`, `environment.json`, previsões, históricos e
modelos por semente. O relatório metodológico e a fonte revisada do TCC ficam,
respectivamente, em `RELATORIO_CORRECAO_LSTM.md` e `tcc_fonte_corrigida/`.

## Reexecução das redes no ambiente GENNAS+MANGUE

Para repetir GRU e LSTM nas sementes 42–46 usando a instalação local do GENNAS,
execute na raiz deste projeto:

```bash
bash scripts/reexecute_gennas_environment.sh
```

O launcher entra no flake Nix original, sem atualizar o lockfile ou instalar
pacotes, e executa o Python da própria `.venv` do GENNAS+MANGUE. O caminho padrão é
`/home/caipira/GENNAS+MANGUE/Mangue_gENNAS_Backup`; a variável `GENNAS_ROOT` permite
informar outro local. É necessário que o ambiente e as dependências Nix já estejam
disponíveis, pois a execução usa `--offline`.

Antes do treinamento, `scripts/13_reexecute_gennas_environment.py` exige que Python,
TensorFlow, tf_keras, NumPy, pandas, scikit-learn, sistema operacional e quantidade
de CPUs coincidam com os 100 manifestos da bateria limpa
`repro_4bfbc6e12e6c_20261125T193256Z`. Também confere os hashes dos dados brutos.
As redes usam `TF_USE_LEGACY_KERAS=1`, limites de uma thread de CPU e oneDNN desativado,
como os workers MPI em `run_evolution.py`. As referências anteriores usaram
Keras 3; mudar para tf_keras faz parte da equiparação ao GENNAS e pode alterar os
resultados numéricos mesmo mantendo os hiperparâmetros.

Os scripts históricos `08_lstm_five_seeds.py` e `11_gru_five_seeds.py` citados nos
registros não estavam presentes neste checkout. O novo runner utiliza os
construtores de `src/models.py` e os protocolos salvos nos artefatos anteriores.
A auditoria compara as configurações das camadas dos 30 modelos novos às dos
arquivos `.keras` anteriores, incluindo unidades, ativações e regularização.

São 30 ajustes, cada um em processo novo: GRU de 512 unidades com StandardScaler
(duas bases × cinco sementes) e LSTM de 64 unidades com dois escaladores
(duas bases × dois escaladores × cinco sementes). Permanecem os orçamentos
anteriores: GRU com até 16 épocas, lote 128 e paciência 3; LSTM com até 100 épocas,
lote 32 e paciência 10. Ambas usam dropout 0,20, Adam/MSE, `shuffle=False` e
restauração dos melhores pesos por `val_loss`. A LSTM seleciona o escalador pelo
menor RMSE médio de validação na escala original. A escolha é persistida antes de
carregar as janelas de teste. Os escaladores são reajustados exclusivamente no
treino, evitando desserializar pickles de outra versão do scikit-learn, e suas
transformações são conferidas contra as janelas históricas.

As saídas ficam em `data/baseline/reexecution_gennas_environment_20261127/`:
ambiente efetivo, auditoria dos 100 manifestos, locks, pacotes instalados,
protocolo e hashes, modelos/históricos/previsões por semente, seleção por base,
`validation_individual.csv`, `test_individual.csv`, `summary.csv` (DP amostral) e
`previous_comparison.csv`. O diretório de saída deve ser novo; use `--output CAMINHO`
para outra repetição. `complete.json` é criado somente após conferir os 30
resultados de validação, os 20 de teste, as métricas recalculadas das previsões e
o alinhamento dos alvos e timestamps. Os resultados anteriores são preservados.

Depois da conclusão, execute a auditoria independente, que utiliza apenas a
biblioteca padrão do Python:

```bash
python scripts/14_audit_reexecution.py
```

Para reproduzir a auditoria da execução de 27/11, use um checkout temporário
com a versão de `src/models.py` registrada no `protocol.json` dessa execução.
O arquivo foi atualizado depois para permitir a GRU sem dropout de 30/11;
por isso, no checkout atual, o comando acima para na conferência do hash da
fonte. O resultado da auditoria original está em
`data/baseline/reexecution_gennas_environment_20261127/independent_audit.json`.

Ela produz `independent_audit.json`, conferindo hashes, conjuntos de sementes,
arquiteturas históricas, restauração dos melhores pesos, seleção antes do teste,
ausência de teste para escaladores rejeitados, ambiente de cada ajuste e versões
dos pacotes principais contra o `uv.lock` do GENNAS.

A reexecução de 27/11/2026 concluiu os 30 ajustes e os 20 testes; a auditoria
independente passou. O ambiente efetivo foi Python 3.13.15, TensorFlow/tf_keras
2.21.0, NumPy 2.5.3, pandas 3.0.6 e scikit-learn 1.9.1, com GPU NVIDIA RTX 2000
Ada Generation e driver 595.71.05. O RMSE de teste na escala original de OT ficou:

| Referência | ETTh1, média ± DP amostral | ETTh2, média ± DP amostral |
|---|---:|---:|
| GRU 512, Standard | 0,724008 ± 0,033474 | 1,514851 ± 0,403383 |
| LSTM 64, escalador selecionado | 0,640828 ± 0,007442 | 0,810576 ± 0,043332 |

A validação selecionou MinMax para a LSTM em ETTh1 e Standard em ETTh2.
`previous_comparison.csv` registra as diferenças em relação às referências
anteriores; essas diferenças abrangem a mudança de ambiente, backend Keras e
dispositivo, sem isolar a contribuição de cada componente. Os relatórios e as
tabelas anteriores continuam documentando as execuções históricas.

O ambiente dos manifestos do GENNAS descreve o coordenador; o estado histórico
das GPUs dos workers não foi registrado. As redes fixas não executam a busca
MPI: mesmo com o mesmo software, seus tempos de `fit` e a duração total de uma
busca medem trabalhos diferentes e não constituem um teste de aceleração.

### Reexecução isolada da GRU sem dropout (30/11/2026)

A arquitetura mais frequente entre as vencedoras por validação foi
`Input(24,7) → GRU(512) → Dense(1)`, sem dropout (16 das 100 buscas). A GRU fixa
foi reexecutada nessa configuração, em ETTh1 e ETTh2, com as sementes 42–46.
Foram mantidos `StandardScaler`, Adam/MSE, lote 128, até 16 épocas,
`shuffle=False` e parada antecipada em `val_loss` com paciência 3. O teste foi
acessado somente depois das cinco validações de cada base. A execução não
altera a referência histórica com dropout nem a LSTM.

| Base | GRU anterior, dropout 0,20 | GRU sem dropout | Persistência |
|---|---:|---:|---:|
| ETTh1 | 0,724008 ± 0,033474 | 0,756592 ± 0,022756 | 0,654184 |
| ETTh2 | 1,514851 ± 0,403383 | 1,459579 ± 0,540411 | 1,331231 |

Valores: RMSE de teste na escala original de OT; média ± desvio padrão amostral
de cinco sementes para a GRU. Em ETTh2, os RMSEs por semente sem dropout foram
2,413045; 1,102359; 1,353752; 1,211339; 1,217399, respectivamente.
A semente 42 apresentou viés médio de +1,876 em OT no teste, ante +0,327 na
validação. Assim, remover o dropout não resolveu a instabilidade nem tornou a
média superior à persistência. A diferença entre validação e teste sugere
problema de generalização nessa semente; não demonstra, isoladamente, falha
numérica do treinamento.

O protocolo, os modelos, os históricos, as previsões, a comparação semente a
semente e as verificações ficam em
`data/baseline/gru_512_no_dropout_20261130/`. Para repetir em um diretório novo:

```bash
bash scripts/reexecute_gru_no_dropout.sh --output data/baseline/minha_repeticao_gru
```
