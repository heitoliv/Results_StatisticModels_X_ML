# Diagnósticos e escolha de ordens ARIMA/SARIMA: texto de trabalho para o Capítulo 3

Este arquivo separa o **protocolo que pode ser adotado em uma análise futura** daquilo que os registros da bateria histórica de ETTh1/ETTh2 efetivamente comprovam. Ele não transforma os diagnósticos calculados depois da fixação das ordens em uma seleção histórica documentada.

## 1. O que foi realmente executado

O script [`scripts/02_statistical_analysis.py`](scripts/02_statistical_analysis.py) chama `run_target_analysis` com **apenas a partição de treino** de cada base. Os testes recaem sobre a coluna `OT` em nível, com 12.194 observações, e sobre sua **primeira diferença ordinária**, `OT[t]−OT[t−1]`, com 12.193 observações. Não usam as seis covariáveis, validação ou teste. A regressão auxiliar ADF foi chamada com `autolag="AIC"` e `regression="c"` implícito; o KPSS com `regression="c"` e `nlags="auto"`. O nível de significância usado nos indicadores salvos é 5%. O AIC do ADF escolhe apenas defasagens dessa regressão auxiliar; **não seleciona (p,d,q)**. [Documentação oficial do ADF](https://www.statsmodels.org/v0.14.6/generated/statsmodels.tsa.stattools.adfuller.html), [documentação oficial do KPSS](https://www.statsmodels.org/v0.14.6/generated/statsmodels.tsa.stattools.kpss.html).

| Teste | Hipótese nula com `regression="c"` | Alternativa | Decisão a 5% |
|---|---|---|---|
| ADF | Há raiz unitária | Não há raiz unitária na especificação com constante | Rejeitar se `p < 0,05` |
| KPSS | Estacionariedade em torno de uma constante | Não estacionariedade em nível | Rejeitar se `p < 0,05` |

`KPSS = 0,01` ou `0,10` é um **limite da tabela de interpolação**, não o valor-p exato: leia `≤0,01` ou `≥0,10`. `ADF = 0,0` na primeira diferença resulta de arredondamento/subfluxo numérico; relate `p < 0,001`, não `p = 0`. A [documentação do KPSS](https://www.statsmodels.org/v0.14.6/generated/statsmodels.tsa.stattools.kpss.html) descreve esses limites.

## 2. Resultados conferidos no treino

Os valores abaixo foram reproduzidos diretamente dos CSVs de treino com `statsmodels` 0.14.6 por [`scripts/16_audit_arima_diagnostics.py`](scripts/16_audit_arima_diagnostics.py); as estatísticas, defasagens selecionadas e avisos constam em [`stationarity_audit.csv`](data/statistics/order_diagnostics_train/stationarity_audit.csv).

| Base / série testada | ADF estatística; p | ADF lags | KPSS estatística; p | KPSS lags | ACF lag 24 |
|---|---:|---:|---:|---:|---:|
| ETTh1, `OT` em nível | −3,48646; 0,008342 | 39 | 5,20572; ≤0,01 | 68 | 0,92245 |
| ETTh1, `ΔOT` | −21,30983; <0,001 | 40 | 0,01268; ≥0,10 | 41 | 0,1574 |
| ETTh2, `OT` em nível | −3,41292; 0,010526 | 40 | 2,52188; ≤0,01 | 67 | 0,92840 |
| ETTh2, `ΔOT` | −21,72089; <0,001 | 40 | 0,01722; ≥0,10 | 52 | 0,5808 |

Na primeira diferença, ACF/PACF no lag 1 foram `−0,0106/−0,0106` em ETTh1 e `0,6242/0,6242` em ETTh2; no lag 24, `0,1574/0,1333` e `0,5808/0,1572`. Esses números vêm de [`scripts/10_arima_order_diagnostics.py`](scripts/10_arima_order_diagnostics.py), também aplicado somente ao treino. A ACF/PACF em nível e a correlação na defasagem diária constam dos artefatos históricos; correlação de Pearson da série com sua versão deslocada (`0,9247/0,9297`) e ACF estimada (`0,9225/0,9284`) são medidas diferentes, embora próximas.

## 3. O que se pode dizer sobre `d = 1`

Em nível, **ambos os testes rejeitam suas hipóteses nulas distintas**: o ADF rejeita raiz unitária, mas o KPSS rejeita estacionariedade em torno de constante. Isso não prova que `OT` seja I(1), nem que `d=0` seja suficiente. Pode refletir tendência determinística, mudança estrutural ou inadequação das especificações com somente constante; esses mecanismos não foram isolados. Após diferenciar uma vez, os resultados são compatíveis com uma série estacionária sob os dois testes utilizados: o ADF rejeita raiz unitária e o KPSS não rejeita estacionariedade em nível. Isso torna `d=1` uma **especificação plausível a examinar**, mas uma série originalmente estacionária também pode ser diferenciada em excesso.

`d=1` foi mantido **como parte da ordem fixa comum dos baselines**, não como resultado demonstrado de uma regra de seleção. Os registros não contêm comparação de `d=0` e `d=1` por validação, AIC/BIC comparáveis, diagnóstico de resíduos dos modelos ajustados ou análise de estabilidade estrutural que reconstrua a escolha original. O relatório histórico da ordem fixa é uma limitação metodológica; os diagnósticos posteriores contextualizam a configuração sem provar sua necessidade ou otimalidade. O modelo estatístico é ajustado com as 12.193 linhas de treino a partir da segunda observação, por alinhamento das covariáveis defasadas; os testes acima usam as 12.194 observações originais do treino.

## 4. Procedimento recomendado **para uma seleção futura**, não executado na bateria

1. **Fixar a fronteira temporal antes da inspeção:** testar estacionariedade e examinar ACF/PACF apenas em `OT` do treino. Registrar versão da biblioteca, parâmetros (`regression`, `autolag`, `nlags`), estatística, defasagens usadas, valor-p, valores críticos e limites de interpolação. Manter validação para escolher configurações e teste para a avaliação final.
2. **Escolher a diferenciação ordinária:** comparar nível, `ΔOT` e, somente se necessário, diferenciações adicionais. Usar ADF e KPSS como diagnósticos complementares, testar termos determinísticos coerentes com a série (`c` e, se houver tendência, `ct`), examinar gráficos/rupturas e evitar concluir `d` por um único valor-p. Incluir `d=0` e `d=1` como candidatos se a evidência permanecer ambígua. Diferenciação excessiva pode induzir autocorrelação negativa no lag 1 e piorar previsão.
3. **Definir a sazonalidade:** usar a frequência horária e os picos em 24, 48 e 168 horas para propor `s=24` (ciclo diário), sem inferir automaticamente `P=Q=1` ou `D=0`. Examinar ACF/PACF após a diferença ordinária, e, se necessário, após diferença sazonal (`OT[t]−OT[t−24]`); comparar `D=0` e `D=1` quando a persistência sazonal justificar, registrando o risco de diferenciação excessiva. Não há teste de raiz unitária sazonal arquivado na bateria.
4. **Escolher `p,q,P,Q`:** pré-definir uma grade pequena, por exemplo `p,q,P,Q∈{0,1,2}`, sob cada combinação defensável de `d,D,s`; ACF/PACF apenas sugerem candidatos, não determinam ordens únicas. Ajustar todas as candidatas com as mesmas linhas de treino, convenções de tendência/exógenas e método de estimação; descartar falhas de convergência ou parâmetros instáveis. Comparar AICc/BIC dentro de configurações com base e amostra comparáveis e verificar autocorrelação dos **resíduos ajustados**, especialmente nos lags 24 e 48. O Ljung–Box arquivado neste projeto foi aplicado à `OT` bruta, **não** aos resíduos dos modelos, portanto não valida adequação do ARIMA/SARIMA ajustado. [Documentação oficial de `SARIMAX` e ordens sazonais](https://www.statsmodels.org/v0.14.6/generated/statsmodels.tsa.statespace.sarimax.SARIMAX.html).
5. **Selecionar fora do teste:** usar a validação temporal, com a mesma previsão sequencial de uma hora e métrica principal pré-definida, para escolher entre candidatas sobreviventes; então congelar a regra e avaliar uma vez no teste. Registrar toda a grade, resultados de treino e validação, tratamento de falhas e critério de desempate. ARIMAX/SARIMAX exigem covariáveis conhecidas na origem da previsão; neste projeto, são as seis variáveis em `t−1`.

A notação e a lógica geral de identificação por ACF/PACF seguem Box, Jenkins, Reinsel e Ljung, *Time Series Analysis: Forecasting and Control* (5ª ed., 2015), já citado no TCC como `box2015time`. O livro não fornece as tuplas específicas `(1,1,1)` e `(1,0,1,24)` usadas aqui. O procedimento futuro acima não deve ser descrito no Capítulo 3 como se já tivesse selecionado as ordens históricas.

## 5. Organização sugerida do TCC

No Capítulo 3, apresentar protocolo efetivamente executado, hipóteses ADF/KPSS, divisão temporal, parâmetros de teste, ordens fixas e **limite da decisão original**. Em uma seção de trabalho futuro, incluir o procedimento de seleção proposto, identificado como não executado. No Capítulo 4, manter a tabela de métricas preditivas e um resumo curto dos resultados diagnósticos apenas quando ajudam a interpretar os modelos; não repetir o método ou atribuir às ordens uma otimização não registrada.
