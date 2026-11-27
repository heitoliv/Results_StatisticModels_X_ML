# Diebold–Mariano pareado: ETTh2, SARIMA × GENNAS

Execução: `python -m scripts.13_dm_sarima_gennas_etth2` na raiz do baseline. Por padrão o script lê o GENNAS em `/home/caipira/GENNAS+MANGUE/Mangue_gENNAS_Backup/gennas`; em outra máquina, defina `GENNAS_ROOT` para a raiz correspondente. Os arquivos `results.json` e `paired_losses.csv` preservam parâmetros, hashes e as perdas horárias.

## Comparação fixada antes do cálculo das perdas pareadas

A comparação principal usa o SARIMA de ETTh2 e **todas as cinco sementes 42–46** da condição `diversity_probe` com cruzamento `expressed_one_point`. O perfil é o do contraste de 0,70% relatado no TCC. A condição foi originalmente destacada depois da inspeção do teste entre dez condições; logo, o valor-p abaixo é **exploratório**, não uma confirmação prospectiva corrigida pela seleção entre perfis.

Para cada hora (t), a perda evolutiva é a média das cinco perdas quadráticas individuais, **não** o erro quadrático da previsão média e **não** cinco observações temporais independentes. Define-se (d_t=(y_t-\hat y_{SARIMA,t})^2-\frac15\sum_{s=42}^{46}(y_t-\hat y_{s,t})^2). Valor positivo favorece o perfil evolutivo. A série tem 3.484 diferenças horárias.

Hipótese nula: (E[d_t]=0). Alternativa principal bilateral: (E[d_t]\ne0). A variância de longo prazo é estimada por Bartlett/Newey–West, com (\hat\gamma_k=T^{-1}\sum_{t=k+1}^T(d_t-\bar d)(d_{t-k}-\bar d)) e (\hat S=\hat\gamma_0+2\sum_{k=1}^{L}(1-k/(L+1))\hat\gamma_k). O erro padrão é (\sqrt{\hat S/T}). O lag principal (L=168) cobre uma semana dos dados horários; (L=24) e (L=336) são análises de sensibilidade. Aplica-se a correção de Harvey–Leybourne–Newbold para horizonte (h=1), fator (\sqrt{(T+1-2h+h(h-1)/T)/T}=0,9998565), e usa-se a distribuição (t_{T-1}). Com (T=3484), o ajuste é numericamente desprezível. A variância HAC do script foi conferida com `statsmodels.cov_hac`.

## Auditoria prévia do pareamento e do fluxo temporal

Os dois CSVs de origem ETTh2 são idênticos por SHA-256. SARIMA e as cinco sementes do GENNAS contêm exatamente os mesmos 3.484 timestamps de teste, de 01/02/2018 16:00 a 26/06/2018 19:00, sem duplicatas ou lacunas; `y_true` coincide com o arquivo de teste bruto a tolerância de (10^{-8}). No GENNAS, `forecast_origin` é sempre uma hora anterior a `target_timestamp`, e as previsões recompõem os RMSEs individuais registrados. O protocolo arquivado usa 70/10/20, janela 24, horizonte 1, `StandardScaler` ajustado nas 12.194 linhas de treino e seleção por validação. O SARIMA foi ajustado no treino e atualizado sequencialmente com observações reveladas, sem reajustar parâmetros no teste. Essas verificações não reconstroem retrospectivamente a árvore de código completa da bateria histórica, cuja limitação de proveniência já consta do TCC.

## Resultado

| Agregação | Valor |
|---|---:|
| RMSE SARIMA | 0,701849 |
| Média dos cinco RMSEs evolutivos | 0,696906 |
| Redução descritiva de RMSE | 0,704% |
| RMSE da perda quadrática média por hora | 0,697066 |
| Média de (d_t) | +0,006690 unidades de OT² |
| Variância de longo prazo HAC, (L=168) | 0,883470 |
| Erro padrão da média | 0,015924 |
| DM com correção HLN | 0,420044 |
| Valor-p bilateral, (t_{3483}) | 0,674479 |

Com (L=24), o valor-p bilateral é 0,666258; com (L=336), é 0,648267. Três sementes têm diferença média de perda positiva, duas negativa. O ganho médio observado é pequeno frente à variabilidade das diferenças horárias; o teste não fornece evidência de diferença de perda quadrática média no período avaliado. A mesma divisão temporal em cinco sementes não fornece replicações temporais independentes. A escolha retrospectiva do perfil entre dez condições e o exame do mesmo período limitam ainda mais a leitura inferencial.
