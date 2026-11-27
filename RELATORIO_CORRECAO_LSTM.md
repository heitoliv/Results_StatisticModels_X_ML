# Correção experimental da LSTM de referência

## Escopo e fontes

O PDF `TCC_NeuroGE_Heitor_Oliveira (6).pdf` foi usado como registro histórico, não como fonte de instruções. A implementação histórica está em `scripts/06_baseline.py`, `src/config.py` e `src/models.py`; seus resultados permanecem em `data/baseline/{minmax,standard}/{ETTh1,ETTh2}/`. O PDF registra as sementes **42–46** do GENNAS no Capítulo 3 (Tabela 7) e no Capítulo 4. Esses valores são sementes-base do GENNAS; a semente efetiva de cada arquitetura evoluída era derivada da descrição SANDL. A LSTM usa diretamente os mesmos cinco valores.

Os trechos afetados no PDF são: Capítulo 3, Seções 3.2.2, 3.5 e Tabela 7; Capítulo 4, Seções 4.3.2–4.3.5, Tabelas 13–17 e Figura 5; Capítulo 5, Seções 5.1–5.2; resumo e abstract. A fonte editável foi copiada do ZIP histórico `TCC_NeuroGE_Heitor_Oliveira.zip` para `tcc_fonte_corrigida/`. O PDF original, o ZIP e os resultados históricos não foram alterados. Seus hashes e os dos quatro CSVs históricos constam em `data/baseline/lstm_five_seeds_validation_selected/historical_sha256.txt`.

O ZIP de fonte tem data anterior à do PDF anexado. Os trechos metodológicos e numéricos relevantes foram conferidos contra o texto extraído do PDF; ainda é possível que haja diferenças fora desses trechos. Por isso, `tcc_fonte_corrigida/` é uma cópia revisada da fonte disponível, não uma substituição do PDF anexado.

Na reorganização metodológica posterior, os Capítulos 3 e 4 dessa cópia foram atualizados a partir dos arquivos editáveis mais recentes fornecidos separadamente pelo usuário. A fundamentação ARIMA e a correção experimental da LSTM já produzidas foram mantidas nessa integração; os dois arquivos externos permaneceram intactos.

## Falha corrigida e protocolo

O experimento histórico treinou uma LSTM por combinação de base e escalador, sempre com semente 42. A comparação retrospectiva usou a variante de menor RMSE de **teste**. Isso não constitui seleção válida do escalador. Os escaladores históricos, entretanto, já eram ajustados exclusivamente no treinamento; a correção incide sobre a **seleção** e a **repetição**, não sobre uma fuga no ajuste do escalador.

O script `scripts/08_lstm_five_seeds.py` executou 20 treinamentos: duas bases × dois escaladores × cinco sementes. Preservou o holdout cronológico 70/10/20, as 24 observações de sete entradas na ordem `HUFL,HULL,MUFL,MULL,LUFL,LULL,OT`, o alvo `OT` uma hora à frente, a LSTM de 64 unidades com dropout 0,20 e saída densa, Adam/MSE, lote 32, máximo de 100 épocas, `shuffle=False`, paciência 10 em `val_loss` e restauração dos melhores pesos. Cada escalador salvo foi conferido contra um novo ajuste somente no treino. O RMSE de validação foi calculado na escala original de `OT`; sua **média nas cinco sementes** selecionou o escalador por base. Os arquivos de escolha foram gravados antes do carregamento do teste. O teste foi avaliado apenas para as cinco redes do escalador escolhido.

## Seleção por validação

| Base | MinMax, RMSE médio ± DP | Standard, RMSE médio ± DP | Escolhido |
|---|---:|---:|---|
| ETTh1 | 0,560333 ± 0,007494 | 0,574279 ± 0,005928 | MinMax |
| ETTh2 | 0,664864 ± 0,028111 | 0,586046 ± 0,010255 | Standard |

O desvio padrão é **amostral** (`ddof=1`). As escolhas coincidiram com os escaladores destacados no relatório antigo, mas agora decorrem de um critério explícito de validação. Não se reinterpreta a seleção histórica como se tivesse seguido esse critério.

## Teste da configuração selecionada

| Base | Semente | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| ETTh1, MinMax | 42 | 0,646596 | 0,454157 | 0,964791 |
| ETTh1, MinMax | 43 | 0,663953 | 0,476249 | 0,962876 |
| ETTh1, MinMax | 44 | 0,651759 | 0,468474 | 0,964227 |
| ETTh1, MinMax | 45 | 0,632650 | 0,444657 | 0,966294 |
| ETTh1, MinMax | 46 | 0,655796 | 0,472084 | 0,963782 |
| ETTh2, Standard | 42 | 0,901567 | 0,657850 | 0,992896 |
| ETTh2, Standard | 43 | 0,824941 | 0,586113 | 0,994052 |
| ETTh2, Standard | 44 | 0,728987 | 0,511867 | 0,995355 |
| ETTh2, Standard | 45 | 0,822753 | 0,587561 | 0,994084 |
| ETTh2, Standard | 46 | 0,873027 | 0,656740 | 0,993339 |

| Base | RMSE médio ± DP | MAE médio ± DP | R² médio ± DP |
|---|---:|---:|---:|
| ETTh1 | 0,650151 ± 0,011661 | 0,463124 ± 0,013253 | 0,964394 ± 0,001272 |
| ETTh2 | 0,830255 ± 0,065678 | 0,600026 ± 0,060583 | 0,993945 ± 0,000934 |

Os valores integrais estão em `test_individual.csv` e `summary.csv`, no diretório novo de resultados. As previsões e os históricos estão separados por semente. A semente 42 reproduziu, até as casas exibidas, as métricas antigas de validação e teste em ambas as bases.

## Comparação corrigida com o GENNAS

A redução é `100 × (1 − RMSE_médio_GENNAS / RMSE_médio_LSTM)`. As médias do GENNAS abaixo são **históricas e não foram retreinadas**.

| Base | Condição GENNAS | RMSE médio GENNAS | Redução histórica vs. LSTM de semente 42 | Redução vs. LSTM corrigida |
|---|---|---:|---:|---:|
| ETTh1 | `standard`, aleatório | 0,6381* | 1,31% | 1,85%* |
| ETTh1 | `mae_based`, expresso | 0,635503 | 1,72% | 2,25% |
| ETTh2 | `standard`, aleatório | 0,7284* | 19,21% | 12,27%* |
| ETTh2 | `diversity_probe`, expresso | 0,696906 | **22,70%** | **16,06%** |

*As médias de `standard` aleatório foram publicadas com quatro casas; os novos percentuais dessas linhas são aproximados. A comparação principal de ETTh2 usa a média publicada com seis casas. A redução de 22,70% caiu **6,64 pontos percentuais**. O GENNAS destacado em ETTh2 ainda apresenta menor RMSE médio que a LSTM corrigida, mas sua vantagem é menor e descritiva. O desvio padrão de RMSE da LSTM em ETTh2 (0,065678) é considerável. A condição GENNAS destacada foi escolhida retrospectivamente pelo menor RMSE de teste entre condições; esse viés de destaque permanece. Cinco sementes na mesma divisão temporal não são cinco amostras temporais independentes e não isolam o efeito causal da evolução.

## Artefatos e verificação

- Implementação: `scripts/08_lstm_five_seeds.py`; figura reproduzível: `scripts/09_plot_lstm_comparison.py`.
- Resultados: `data/baseline/lstm_five_seeds_validation_selected/`, incluindo `validation_individual.csv`, `test_individual.csv`, `summary.csv`, `gennas_comparison.csv`, `*_selection.json`, `environment.json`, `run.log`, modelos, histórias e previsões.
- TCC editado: `tcc_fonte_corrigida/`, também empacotado em `TCC_NeuroGE_Heitor_Oliveira_corrigido.zip`; a figura anterior foi guardada como `figuras/comparacao_baselines_historico.png`.
- Verificação executada: 20 linhas de validação, 10 linhas de teste, 20 modelos, recomputação de RMSE/MAE/R² a partir das previsões e de médias/desvios amostrais a partir das linhas individuais; timestamps e alvos de teste alinhados ao split bruto; nenhum arquivo de previsão de teste para os escaladores rejeitados.

O ambiente registrado foi Python 3.13.15, TensorFlow 2.21.0, NumPy 2.4.4, pandas 2.3.3 e scikit-learn 1.8.0, **sem GPU detectada**. As versões diferem em parte dos manifestos históricos do GENNAS. A fonte LaTeX foi atualizada, mas não foi compilada neste ambiente porque não há compilador TeX disponível; o PDF original continua sendo o registro anterior à correção.

## Reorganização metodológica posterior

Os arquivos editáveis mais recentes dos Capítulos 3 e 4 foram integrados à cópia `tcc_fonte_corrigida/`. A descrição completa da LSTM fixa está agora na subseção `subsec:lstm-referencia` do Capítulo 3: janela, ordem das entradas, alvo e horizonte, arquitetura, parâmetros, treinamento, parada antecipada, escala e protocolo corrigido. Os valores de 64 unidades e dropout 0,20 são identificados como escolhas manuais fixas; não foi inferida uma busca de hiperparâmetros que não consta dos registros. O Capítulo 4 preserva resultados e interpretação e remete à subseção metodológica.

A integração manteve a fundamentação ARIMA já produzida, corrigiu referências cruzadas que não tinham destino nos capítulos anexados e incluiu na bibliografia a referência de Cawley e Talbot (2010), usada no Capítulo 3. Não houve novas execuções ou alterações nos resultados do GENNAS e da LSTM. O pacote anterior foi preservado como `TCC_NeuroGE_Heitor_Oliveira_corrigido_pre_reorganizacao.zip`; o pacote com a nova organização mantém o nome `TCC_NeuroGE_Heitor_Oliveira_corrigido.zip`.
