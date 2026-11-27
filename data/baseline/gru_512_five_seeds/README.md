# Referência GRU fixa: ETTh1 e ETTh2

Execução concluída em 24/11/2026. O script é `python -m scripts.11_gru_five_seeds`; `python -m scripts.12_gru_comparison` gera a tabela comparativa após a conclusão. `protocol.json` registra ambiente, configuração, parâmetros e SHA-256 das entradas e do script. `complete.json` só é produzido após dez testes completos.

## Protocolo

- Mesmos arquivos e janelas das referências existentes: sete entradas, histórico 24, horizonte 1, divisão cronológica 70/10/20, 12.170/1.742/3.484 janelas de treino/validação/teste. As janelas de validação e teste só usam contexto passado observado.
- `StandardScaler` fixado antes do ajuste, com parâmetros estimados apenas no treino. Cinco sementes (42–46) por base. Nenhuma seleção de largura ou escalador pela validação ou teste.
- GRU(512, `reset_after=True`) → Dropout(0,20) → Dense(1), 800.769 parâmetros treináveis; Adam padrão, MSE, lote 128, até 16 épocas, `shuffle=False`, early stopping em `val_loss`, paciência 3 e restauração dos melhores pesos. Os pesos são ajustados só no treino; a validação seleciona a época. O teste é carregado apenas depois das cinco validações de cada base. Métricas após inversão para a escala original de OT.
- O tempo `train_seconds` mede `model.fit`, incluindo as validações por época e excluindo a inferência de teste, salvamento e qualquer busca arquitetural. Cada diretório por semente contém modelo, histórico, métricas e previsões de validação e teste. `validation_individual.csv`, `test_individual.csv`, `summary.csv`, `comparison.csv` e `comparison_all_conditions.csv` consolidam os valores.

## Escolha de capacidade

As duas arquiteturas evoluídas destacadas nos capítulos possuem, por contagem de camadas, 595.713 parâmetros (Dense 512 → GRU 256 → saída, ETTh1) e 888.833 (Dense 64 → GRU 512 → saída, ETTh2). Uma GRU fixa de 256 unidades teria 203.777 parâmetros; a de 512 tem 800.769 (+34,4% e −9,9% frente aos exemplos). A escolha de 512 foi feita após a identificação dos exemplos evoluídos e é exploratória. A topologia, a ativação e a regularização não são equivalentes; a LSTM fixa usa outro orçamento de treino e o GENNAS agrega a busca de arquiteturas.

## Resultados de teste

Média ± desvio padrão amostral de cinco sementes, na escala original de OT:

| Base | RMSE | MAE | R² | Fit: média/total (s) |
|---|---:|---:|---:|---:|
| ETTh1 | 0,772382 ± 0,027334 | 0,558319 ± 0,027434 | 0,949710 ± 0,003588 | 44,95 / 224,76 |
| ETTh2 | 1,795775 ± 0,302439 | 1,536562 ± 0,270573 | 0,971176 ± 0,009816 | 38,38 / 191,89 |

| Base | Condição evolutiva | RMSE evolutivo | RMSE GRU | RMSE LSTM |
|---|---|---:|---:|---:|
| ETTh1 | `standard`, aleatório | 0,6381 | 0,772382 | 0,650151 |
| ETTh1 | `mae_based`, expresso | 0,635503 | 0,772382 | 0,650151 |
| ETTh2 | `standard`, aleatório | 0,7284 | 1,795775 | 0,830255 |
| ETTh2 | `diversity_probe`, expresso | 0,696906 | 1,795775 | 0,830255 |

As vinte condições evolutivas dos capítulos estão em `comparison_all_conditions.csv`, todas com RMSE médio inferior ao da GRU nesta execução. As médias evolutivas históricas vêm dos resultados já documentados nos capítulos; as de `standard` foram publicadas com quatro casas. A seleção retrospectiva da condição de menor RMSE no teste torna essa linha exploratória. As diferenças observadas não isolam causalmente o efeito da evolução. Cinco sementes na mesma divisão não representam cinco períodos independentes.

## Verificação

As dez previsões de teste têm 3.484 linhas, instantes únicos e alvos iguais entre as sementes. RMSE, MAE e R² foram recalculados dos arquivos de previsão e conferem com `test_individual.csv`. Os instantes coincidem com os da LSTM existente; os alvos em ETTh1 diferem no máximo 9,5e-7 por arredondamento na inversão de escaladores diferentes.
