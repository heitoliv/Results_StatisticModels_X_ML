# Acurácia direcional em ETTh1 e ETTh2

Reproduzir: `GENNAS_ROOT=/caminho/para/gennas python -m scripts.14_directional_accuracy_all`. A raiz padrão do GENNAS é `/home/caipira/GENNAS+MANGUE/Mangue_gENNAS_Backup/gennas`. `python -m scripts.15_render_directional_tables` gera `tables.tex` a partir dos CSVs. O cálculo usou os 100 arquivos históricos `predictions_test.csv` (duas bases × dois cruzamentos × cinco perfis × cinco sementes), os arquivos de previsão das referências e os CSVs de teste brutos. Não faltaram previsões necessárias.

## Definição comum

Para cada um dos 3.483 pares consecutivos dentro dos 3.484 alvos de teste, `up_real = (y[t] > y[t-1])` e `up_pred = (yhat[t] > yhat[t-1])`. AD é 100 vezes a proporção de igualdades entre esses indicadores. Igualdade exata de valores reais **ou previstos** conta como **“não aumentou”**. O par entre validação e teste fica fora da métrica. Todos os modelos usam os mesmos timestamps e alvos de teste; diferenças de `y_true` por arredondamento de escala foram no máximo `1,755e-6` e ficaram abaixo da tolerância de `2e-6`. As 100 ADs evolutivas reproduziram `test_metrics.json` a erro numérico menor que `1e-10`.

`individual.csv` guarda cada execução, origem e AD; `summary.csv` traz média, desvio padrão amostral e `n` por condição. `n` conta execuções, não pares. Quando `n=1`, o desvio padrão fica ausente. `provenance.json` registra SHA-256 de cada arquivo. As duas LSTMs históricas de ajuste único por base são identificadas como auxiliares para não confundi-las com a LSTM corrigida de cinco sementes. As duas configurações MLP disponíveis são listadas separadamente, sem selecionar escalador pelo teste.

## Desequilíbrio e referência trivial

| Base | Pares | Aumentou | Não aumentou (inclui zero) | Zeros | Classe majoritária no teste | AD trivial |
|---|---:|---:|---:|---:|---:|---:|
| ETTh1 | 3.483 | 1.585 | 1.898 | 280 | 54,4933% não aumentou | 54,4933% |
| ETTh2 | 3.483 | 1.113 | 2.370 | 434 | 68,0448% não aumentou | 68,0448% |

A regra trivial foi definida **só pelo treino**: prever sempre sua classe direcional majoritária. Essa classe é “não aumentou” nas duas bases. A frequência majoritária do teste é relatada como diagnóstico, sem orientar a regra. A persistência é outra referência: prevê o nível anterior e sua sequência de previsões tem AD de 53,9477% em ETTh1 e 86,7930% em ETTh2.

## Leitura dos resultados

As dez condições evolutivas em ETTh1 tiveram AD média de 52,8567% a 53,6893%, abaixo da regra trivial de 54,4933%. Em ETTh2, as dez médias foram de 82,4462% a 82,8711%: acima da regra trivial de 68,0448%, porém abaixo da persistência de 86,7930%. A LSTM fixa de cinco sementes teve AD de 53,5745% ± 0,4994 p.p. em ETTh1 e 80,4594% ± 0,2690 p.p. em ETTh2. Portanto, 82–83% em ETTh2 supera a classe majoritária, mas não demonstra melhor acompanhamento direcional que a persistência. AD não mede magnitude dos erros; considere RMSE/MAE em conjunto.
