# Relatório dos modelos estatísticos e da arquitetura LSTM

## 1. Escopo e fontes

Este relatório descreve o experimento de previsão horária da variável `OT` nos conjuntos **ETTh1** e **ETTh2**, com horizonte de **uma hora**, conforme a configuração e os resultados disponíveis no repositório. Os números abaixo são resultados **já salvos**; este documento não representa uma nova execução dos modelos. As fontes principais são [`src/config.py`](src/config.py), [`src/statistical_models.py`](src/statistical_models.py), [`src/models.py`](src/models.py), [`scripts/06_baseline.py`](scripts/06_baseline.py), os [resultados estatísticos](data/baseline/statistical_models_comparison_test.csv) e os históricos da LSTM em `data/baseline/{minmax,standard}/{ETTh1,ETTh2}/`.

## 2. Dados e processamento

Os arquivos de origem são `data/ETDataset-main/ETT-small/ETTh1.csv` e `ETTh2.csv`. Cada conjunto tem **17.420 observações horárias**, de **2016-07-01 00:00:00** a **2018-06-26 19:00:00**. A leitura converte `date` para data e hora, ordena cronologicamente, remove timestamps duplicados e verifica a presença das sete colunas usadas: `HUFL`, `HULL`, `MUFL`, `MULL`, `LUFL`, `LULL` e `OT`. `OT` é o alvo e também integra o histórico de entrada da LSTM.

| Partição | Observações por conjunto | Período |
|---|---:|---|
| Treino | 12.194 | 2016-07-01 00:00:00 a 2017-11-21 01:00:00 |
| Validação | 1.742 | 2017-11-21 02:00:00 a 2018-02-01 15:00:00 |
| Teste | 3.484 | 2018-02-01 16:00:00 a 2018-06-26 19:00:00 |

A divisão é cronológica, aproximadamente **70%/10%/20%**, sem embaralhamento. O treino é a única partição usada para ajustar parâmetros dos modelos e escaladores. A validação serve para avaliação intermediária e para a parada antecipada da LSTM; o teste serve para avaliação final.

### Análise estatística prévia

O script [`scripts/02_statistical_analysis.py`](scripts/02_statistical_analysis.py) analisa apenas o treino. Ele salva estatísticas descritivas, tendência linear, ADF, KPSS, ACF/PACF, Ljung–Box, correlações nas defasagens 24 e 168 e decomposições STL robustas com períodos 24 e 168 em `data/statistics/<dataset>/`.

| Série de treino | ADF, valor-p | KPSS, valor-p | Correlação em 24 h | Correlação em 168 h |
|---|---:|---:|---:|---:|
| ETTh1, `OT` | 0,0083 | 0,0100 | 0,9247 | 0,8443 |
| ETTh2, `OT` | 0,0105 | 0,0100 | 0,9297 | 0,8254 |

O ADF rejeita raiz unitária a 5%, enquanto o KPSS rejeita estacionariedade em nível; os testes, portanto, não dão uma conclusão única para a série original. Após a primeira diferença, ambos os conjuntos passam nos critérios registrados pelo projeto (ADF valor-p próximo de zero; KPSS valor-p registrado como 0,10). A forte correlação em 24 horas sustenta examinar sazonalidade diária, mas as ordens usadas abaixo são **baselines fixos**, não uma seleção automática ou uma otimização documentada a partir desses testes.

### Preparação específica por família de modelos

- **ARIMA, ARIMAX, SARIMA e SARIMAX:** recebem os splits **brutos**, na escala original de `OT`. O ajuste usa `OT` das posições 1 até o fim do treino; a primeira observação é descartada para alinhar as covariáveis defasadas nos modelos exógenos. ARIMAX/SARIMAX usam as seis variáveis diferentes de `OT` observadas em **t−1** para prever `OT` em **t**. Os modelos sem `X` usam somente o histórico de `OT`.
- **LSTM:** recebe MinMaxScaler no intervalo `[0, 1]` ou StandardScaler, ajustado separadamente **apenas com o treino** das sete variáveis. Validação e teste recebem somente `transform`. As janelas têm **24 passos × 7 variáveis** e alvo `OT` **um passo à frente**; são criadas sobre a sequência concatenada e atribuídas à partição pelo timestamp do alvo. Assim, o primeiro alvo da validação ou do teste pode usar as 24 horas observadas antes dele, inclusive no split anterior, sem usar valores futuros. As matrizes de treino têm formato **(12.170, 24, 7)**, e validação/teste têm 1.742/3.484 janelas, respectivamente. Os escaladores e splits transformados ficam em `data/processed/`; as janelas, em `data/windows/`.

## 3. Modelos estatísticos: configuração e inferência

| Modelo | Implementação | Ordem não sazonal `(p,d,q)` | Ordem sazonal `(P,D,Q,s)` | Variáveis exógenas |
|---|---|---|---|---|
| ARIMA | `statsmodels.tsa.arima.model.ARIMA` | `(1,1,1)` | — | Não |
| ARIMAX | `statsmodels.tsa.statespace.sarimax.SARIMAX` | `(1,1,1)` | — | Seis variáveis em t−1 |
| SARIMA | `statsmodels.tsa.statespace.sarimax.SARIMAX` | `(1,1,1)` | `(1,0,1,24)` | Não |
| SARIMAX | `statsmodels.tsa.statespace.sarimax.SARIMAX` | `(1,1,1)` | `(1,0,1,24)` | Seis variáveis em t−1 |

O limite de otimização é **100 iterações**. Nos três modelos implementados com `SARIMAX`, `enforce_stationarity=False` e `enforce_invertibility=False`; o ARIMA usa os padrões de sua classe. Avisos de convergência são suprimidos durante o ajuste, e o projeto não salva um diagnóstico de convergência. Logo, os resultados não permitem afirmar que todos os otimizadores convergiram. Cada modelo é ajustado **uma vez por conjunto**.

Na validação e no teste, a previsão é **recursiva de um passo à frente**: prevê-se `OT` em t com o estado disponível até t−1 e, em seguida, o estado é atualizado com o `OT` realmente observado em t por `extend`. Não há reestimação dos parâmetros. Para iniciar o teste, o script reconstrói o estado a partir do ajuste no treino e das observações reais da validação. Isso representa avaliação sequencial com atualização por observações, e não previsão livre de todo o horizonte de teste a partir de uma única origem.

### Resultados em validação

Todas as métricas abaixo estão na **escala original de `OT`**. Menores MAE, RMSE e MAPE são melhores; maior R² é melhor.

| Conjunto | Modelo | MAE | RMSE | MAPE (%) | R² |
|---|---|---:|---:|---:|---:|
| ETTh1 | ARIMA | 0,4034 | 0,5646 | 13,59 | 0,9457 |
| ETTh1 | ARIMAX | 0,4086 | 0,5620 | 13,87 | 0,9462 |
| ETTh1 | SARIMA | 0,3965 | **0,5379** | 13,73 | **0,9507** |
| ETTh1 | SARIMAX | **0,3957** | 0,5385 | **13,68** | 0,9506 |
| ETTh2 | ARIMA | 0,4500 | 0,7064 | 6,33 | 0,9849 |
| ETTh2 | ARIMAX | 0,4510 | 0,7065 | 6,92 | 0,9849 |
| ETTh2 | SARIMA | **0,4175** | **0,5757** | **6,01** | **0,9900** |
| ETTh2 | SARIMAX | 0,4193 | 0,5771 | 6,58 | 0,9900 |

### Resultados em teste

| Conjunto | Modelo | MAE | RMSE | MAPE (%) | R² | Ajuste (s) |
|---|---|---:|---:|---:|---:|---:|
| ETTh1 | ARIMA | 0,4486 | 0,6543 | 8,85 | 0,9639 | 0,78 |
| ETTh1 | ARIMAX | 0,4458 | 0,6446 | 8,93 | 0,9650 | 7,20 |
| ETTh1 | SARIMA | 0,4277 | 0,6257 | 8,72 | 0,9670 | 9,62 |
| ETTh1 | SARIMAX | **0,4246** | **0,6215** | **8,65** | **0,9675** | 61,60 |
| ETTh2 | ARIMA | 0,5692 | 0,8361 | 3,13 | 0,9939 | 0,23 |
| ETTh2 | ARIMAX | 0,5708 | 0,8367 | 3,26 | 0,9939 | 1,63 |
| ETTh2 | SARIMA | **0,4964** | **0,7018** | **2,82** | **0,9957** | 5,53 |
| ETTh2 | SARIMAX | 0,4974 | 0,7030 | 2,85 | 0,9957 | 35,64 |

O termo sazonal reduziu o RMSE de teste em cerca de **5,0% no ETTh1** (SARIMAX ante ARIMA) e **16,1% no ETTh2** (SARIMA ante ARIMA). O acréscimo das seis covariáveis defasadas trouxe ganho pequeno no ETTh1 e leve piora no ETTh2, quando se compara SARIMAX com SARIMA. O custo de ajuste do SARIMAX foi substancialmente maior. Os segundos medem somente `fit`, excluindo previsões e geração de arquivos; dependem do ambiente em que os resultados foram produzidos.

## 4. Arquitetura e treinamento da LSTM

| Camada/etapa | Configuração |
|---|---|
| Entrada | Sequência `(24, 7)` em `float32` |
| LSTM | 64 unidades; `return_sequences=False` |
| Dropout | Taxa 0,20 após a LSTM |
| Saída | `Dense(1)`, uma previsão de `OT` |
| Compilação | Otimizador Adam; perda MSE; métrica adicional MAE |
| Ajuste | Máximo de 100 épocas; lotes de 32; `shuffle=False` |
| Parada antecipada | Monitora `val_loss`, modo `min`, paciência de 10 épocas, restaura os melhores pesos |
| Sementes | 42 para Python, NumPy e TensorFlow/Keras |

A arquitetura contém **18.497 parâmetros treináveis**: 18.432 na LSTM e 65 na camada densa. O dropout não tem parâmetros. O teste não entra no ajuste da rede nem na parada antecipada. O arquivo `.keras`, o histórico por época e as previsões de validação/teste são salvos por combinação de conjunto e escalador. A configuração da GPU usa `memory growth` quando o TensorFlow detecta uma GPU; sem GPU detectada, a LSTM roda em CPU. Os modelos estatísticos rodam em CPU. O repositório não registra versões fixas de pacotes, hardware ou versão do driver, portanto não há base para atribuir os tempos salvos a uma configuração física específica.

| Conjunto | Escalador | Épocas executadas | Melhor época por `val_loss` | MAE teste | RMSE teste | R² teste | Ajuste (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| ETTh1 | MinMax | 39 | 29 | 0,4542 | 0,6466 | 0,9648 | 74,83 |
| ETTh1 | Standard | 28 | 18 | 0,4683 | 0,6613 | 0,9632 | 60,94 |
| ETTh2 | MinMax | 30 | 20 | 0,9910 | 1,2539 | 0,9863 | 56,39 |
| ETTh2 | Standard | 32 | 22 | 0,6579 | 0,9016 | 0,9929 | 63,29 |

Na validação, a LSTM obteve MAE/RMSE/R² de **0,4166/0,5716/0,9443** (ETTh1, MinMax), **0,4339/0,5818/0,9423** (ETTh1, Standard), **0,5310/0,7084/0,9849** (ETTh2, MinMax) e **0,4219/0,5781/0,9899** (ETTh2, Standard). Os números de épocas vêm dos respectivos arquivos `lstm_training_history.csv`; a melhor época é a de menor `val_loss` registrada, cujos pesos são restaurados antes da avaliação.

No ETTh1, MinMax produziu o menor RMSE da LSTM; no ETTh2, Standard foi claramente melhor. Entre os resultados apresentados, os modelos estatísticos sazonais ainda tiveram RMSE de teste menor que as duas variantes da LSTM em ambos os conjuntos. Essas comparações usam somente a escala original de `OT`.

### Interpretação das métricas

O código calcula MAE, RMSE, MAPE e R². Para a LSTM, as previsões normalizadas são invertidas com o escalador do treino antes das métricas principais. O MAPE ignora alvos cujo módulo seja **≤ 10⁻⁸**, mas permanece muito sensível a valores **próximos de zero**. No ETTh1 há ocorrências de `OT` igual a zero e valores muito pequenos; os MAPEs salvos da LSTM nessa série chegam a milhões por cento após a inversão de escala. Eles não são informativos para hierarquizar esses modelos. Recomenda-se interpretar **MAE e RMSE na escala original** como indicadores principais e R² como complemento. Não se deve comparar MAE/RMSE normalizados entre escaladores diferentes.

## 5. Reprodução e artefatos

Instale as dependências listadas em [`requirements.txt`](requirements.txt) e execute, a partir da raiz do projeto:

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

`scripts.01_collect_inspect` pode substituir `scripts.01_eda` quando se deseja somente a inspeção textual. A ordem 03–07 é necessária para reconstruir splits, escaladores, janelas, treinamento e comparações. `scripts.06_baseline` executa primeiro as quatro combinações LSTM/MLP (dois conjuntos × dois escaladores) e depois os quatro modelos estatísticos em cada conjunto. Os modelos podem ser lentos, especialmente os sazonais com covariáveis. A lista de dependências não fixa versões; para reprodução estrita, convém registrar versões do Python e dos pacotes, sistema operacional e dispositivo TensorFlow da execução.

Principais arquivos de saída:

- [`data/baseline/baseline_all_results.csv`](data/baseline/baseline_all_results.csv): métricas de todas as combinações, separadas por `scaler`, `dataset`, `model` e `split`.
- [`data/baseline/statistical_models_comparison_test.csv`](data/baseline/statistical_models_comparison_test.csv): modelos estatísticos no teste.
- `data/baseline/raw/<dataset>/`: resultados e previsões dos modelos estatísticos na escala original.
- `data/baseline/<minmax|standard>/<dataset>/`: modelo `.keras`, histórico de treinamento, resultados e previsões da LSTM.
- [`data/baseline/baseline_all_predictions.csv`](data/baseline/baseline_all_predictions.csv) e [`data/baseline/plots/`](data/baseline/plots/): previsões consolidadas e gráficos, inclusive ampliação dos últimos 168 pontos do teste.

## 6. Síntese

Para previsão **sequencial de uma hora à frente**, os resultados salvos favorecem **SARIMAX no ETTh1** e **SARIMA no ETTh2** pelo RMSE de teste. A sazonalidade diária foi o componente mais útil entre as alternativas estatísticas avaliadas; as seis covariáveis defasadas não melhoraram o ETTh2. A LSTM foi definida como uma camada recorrente de 64 unidades com entrada de 24 horas e saída univariada, treinada com parada antecipada e dois tipos de escalonamento. Sua melhor configuração foi MinMax para ETTh1 e Standard para ETTh2, mas ficou atrás dos melhores modelos estatísticos sazonais neste protocolo.
