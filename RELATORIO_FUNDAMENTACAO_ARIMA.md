# Fundamentação das ordens ARIMA/SARIMA

## Origem e correspondência das configurações

As ordens estão fixadas em `src/config.py` e são repassadas por `scripts/06_baseline.py` a `src/statistical_models.py`. Os arquivos históricos de resultados foram preservados.

| Modelo histórico | Classe usada | `order=(p,d,q)` | `seasonal_order=(P,D,Q,s)` | Covariáveis |
|---|---|---|---|---|
| ARIMA | `statsmodels.ARIMA` | `(1,1,1)` | nenhuma | nenhuma |
| ARIMAX | `statsmodels.SARIMAX` | `(1,1,1)` | padrão sem componente sazonal | seis variáveis diferentes de `OT` em `t−1` |
| SARIMA | `statsmodels.SARIMAX` | `(1,1,1)` | `(1,0,1,24)` | nenhuma |
| SARIMAX | `statsmodels.SARIMAX` | `(1,1,1)` | `(1,0,1,24)` | as mesmas seis variáveis em `t−1` |

`p/P` e `q/Q` são as ordens autorregressivas e de médias móveis, `d/D` as diferenças ordinária e sazonal, e `s=24` representa um dia em dados horários. Esta correspondência confere com a [documentação de `SARIMAX`](https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.sarimax.SARIMAX.html). A presença das covariáveis não muda as ordens de `OT`.

Não encontrei registro de como as tuplas foram originalmente escolhidas. O comentário anterior de `src/config.py` as descrevia como ordens simples para baselines reproduzíveis e sugeria ajuste futuro com ACF/PACF. Não há código ou tabela de comparação AIC/BIC entre ordens candidatas. O `autolag="AIC"` em `src/statistics_analysis.py` pertence **apenas ao teste ADF**: ele seleciona defasagens da regressão auxiliar do teste, conforme a [documentação de `adfuller`](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html). Ele não seleciona modelos ARIMA.

## Evidência disponível no treino

Os CSVs históricos em `data/statistics/ETTh1/` e `data/statistics/ETTh2/` foram produzidos por `scripts/02_statistical_analysis.py` somente com treinamento. Incluem ACF/PACF da série em nível, ADF, KPSS, correlações em 24 e 168 horas e STL. A análise complementar de ACF/PACF da **primeira diferença**, também só no treino, está em `data/statistics/order_diagnostics_train/<dataset>/OT_first_difference_acf_pacf.csv` e é reproduzida por `scripts/10_arima_order_diagnostics.py`. Ela foi feita nesta revisão, não no procedimento histórico de escolha das ordens.

| Diagnóstico de `OT` no treino | ETTh1 | ETTh2 |
|---|---:|---:|
| ACF em nível, lag 24 | 0,9225 | 0,9284 |
| ADF em nível, valor-p | 0,00834 | 0,01053 |
| KPSS em nível, valor-p registrado | 0,01 | 0,01 |
| ADF após primeira diferença, valor-p | < 0,001 | < 0,001 |
| KPSS após primeira diferença, valor-p registrado | ≥ 0,10 | ≥ 0,10 |
| ACF/PACF da primeira diferença, lag 1 | −0,0106 / −0,0106 | 0,6242 / 0,6242 |
| ACF/PACF da primeira diferença, lag 24 | 0,1574 / 0,1333 | 0,5808 / 0,1572 |

Os valores-p extremos do KPSS são limites da tabela de referência da implementação, não estimativas exatas além deles. ADF e KPSS em nível dão sinais distintos; depois de uma diferença, ambos são compatíveis com estacionariedade segundo os limiares registrados. Isso oferece uma razão para testar `d=1`, sem provar que seja a única escolha. A dependência na defasagem 24, inclusive após a primeira diferença, fundamenta o período diário `s=24`, especialmente em ETTh2. A defasagem 1 da primeira diferença de ETTh1 não apoia uma identificação inequívoca de `p=q=1` para as duas bases.

## Classificação da justificativa

- **`(1,1,1)` não sazonal:** `d=1` tem apoio nos diagnósticos de estacionariedade; `p=q=1` é uma especificação fixa de baixa ordem, sem seleção documentada por ACF/PACF ou AIC/BIC.
- **`(1,0,1,24)` sazonal:** `s=24` corresponde à periodicidade diária e à autocorrelação observada; `P=Q=1` e `D=0` são escolhas heurísticas parcimoniosas. Não há teste de raiz unitária sazonal, comparação de ordens candidatas ou diagnóstico de resíduos arquivado que comprove essas escolhas.
- **ARIMAX/SARIMAX:** reutilizam as mesmas ordens, acrescentando as seis covariáveis disponíveis no passo anterior. Não houve seleção separada de ordens para as variantes exógenas.

O livro de Box, Jenkins, Reinsel e Ljung fornece a base metodológica da modelagem e dos diagnósticos, **não** essas tuplas específicas. A referência já existia em `references.bib`; completei edição, ISBN e URL conferidos na [página da editora Wiley](https://www.wiley.com/en-us/time-series-analysis-forecasting-and-control-5th-edition-p-9781118675021).

## Alterações realizadas

1. Incluí no Capítulo 3 uma subseção que explicita as ordens, os diagnósticos, o caráter heurístico e a ausência de seleção por AIC/BIC, com `\cite{box2015time}`.
2. Completei os metadados da entrada `box2015time` em `tcc_fonte_corrigida/references.bib`.
3. Adicionei `scripts/10_arima_order_diagnostics.py` e os dois CSVs complementares calculados exclusivamente no treino.
4. Esclareci o comentário de `src/config.py` e o `README.md`. Os valores das ordens e os resultados históricos não foram modificados.

A fonte LaTeX revisada foi novamente empacotada em `TCC_NeuroGE_Heitor_Oliveira_corrigido.zip`. Não há compilador TeX disponível neste ambiente para gerar e revisar um novo PDF.
