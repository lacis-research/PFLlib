# Argumentos do HeraFL

[Índice](../herafl.md) · [Fórmulas](matematica.md) · [Reprodução](experimentos.md)

Retrato do [start.sh](../../start.sh) local em 16/12/2026, sem sobrescritas. A coluna padrão vem do parser de [main.py](../../system/main.py). A seta indica ajuste para HeraFL quando o argumento está ausente. Traço indica opção externa ou sem símbolo. Variáveis vazias recebem o padrão do shell. Os argumentos adicionais chegam por último a cada processo, inclusive aos outros algoritmos. Para opções exclusivas, restrinja `ALGORITHMS=HERAFL`.

Locais abreviados na tabela correspondem a [preparo](../../tools/prepare_dataset.py), [base FedLoad](../../system/flcore/servers/serverfedload.py), [servidor v3](../../system/flcore/servers/serverheraprototype.py), [cliente v3](../../system/flcore/clients/clientheraprototype.py), [cliente base FedLoad](../../system/flcore/clients/clientfedload.py), [política](../../system/flcore/heterogeneity/semantic.py) e [protocolo](../../system/flcore/heterogeneity/prototype_protocol.py).

| Parâmetro e argumento | Símbolo | Padrão | start.sh | Efetivo | Finalidade | Efeito ou domínio | Uso |
|---|---|---|---|---|---|---|---|
| MINICONDA_DIR | — | — | ~/miniconda3 | se conda ausente do PATH | localizar Conda | ativa pfllib | shell |
| PYTHON | — | — | python | ambiente ativado | interpretador | também prepara e compara | shell |
| DATASET -data | — | MNIST | mnist | MNIST_non-iid_balance_K30_dir | dados | nome derivado da partição | preparo e main |
| SCENARIO --scenario | — | iid → metadados | non-iid | non-iid | distribuição | iid omite sufixo de partição | preparo |
| BALANCE --balance | — | balance no preparo | balance | true | metadados | dir não garante tamanhos iguais | preparo |
| PARTITION --partition | — | dir no preparo | dir | dir | divisão não IID | pat, dir ou exdir | preparo |
| --output-name | — | pasta nativa | nome composto | igual a -data | isolar cenários | identifica o cache | preparo |
| NUM_CLIENTS -nc e --num-clients | K | 20 → metadados | 30 | 30 | população | inteiro positivo, altera partição | preparo e base |
| -ncl | C | 10 → metadados | retorno do preparo | 10 | classes | define cabeça e discrepância | main e protocolo |
| ALGORITHMS -algo | — | FedAvg | HERAFL FedLoad FedAvg | HERAFL primeiro | sequência | um processo por método | shell e main |
| MODEL -m | — | CNN | cnn | FedAvgCNN | rede | CNN, DNN, VGG11 ou VGG16, conferir entradas | main |
| DEVICE -dev | — | cuda | cuda | cuda ou cpu | computação | recua para CPU sem CUDA | main |
| DEVICE_ID -did | — | 0 | 0 | 0 | visibilidade CUDA | sem efeito em CPU | main |
| GOAL -go | — | test | start-data-hora-PID | dinâmico | identificar ensaio | use nome único | servidor e comparação |
| --experiment-id | — | default | GOAL_MODEL | sufixo _CNN | pasta | servidor sanitiza nome | servidor |
| NUM_ROUNDS -gr | T | 2000 → 100 | 100 | 100 | horizonte | inteiro ≥0, requer avaliação para resumo | servidor |
| SELECTION_FRACTION -jr | ρ | 1 → 0,1 | .2 | 6 de 30 | participação | (0,1], mínimo um | base |
| LOCAL_EPOCHS -ls | E | 1 → 10 | 10 | 10 | passes locais | ≥1, aumenta computação | cliente |
| BATCH_SIZE -lbs | B | 10 → 64 | 64 | 64 | lote | positivo, altera negativos RPCL | cliente |
| LEARNING_RATE -lr | η | 0,005 CNN | 0.001 | 0,001 | passo | explícito também em VGG | cliente base |
| EVAL_GAP -eg | g | 1 | 1 | 1 | periodicidade | inteiro ≥1, maior reduz avaliações | servidor |
| POLICY_SEED --policy-seed | s inicial | 42 | 42 | 42 na execução 0 | aleatoriedade | perfis, validação e agenda | main e base |
| RESOURCE_PRESET --resource-preset | — | mininet | paper | paper | perfis | muda banda e janela | base |
| PRUNING_ARMS --pruning-arms | 𝒜 | 20 de 0,0625 a 1 | 10 de 0,5 a 1 | lista abaixo | larguras | distintas em (0,1] | base e poda |
| BANDIT_ALPHA --bandit-alpha | α | 1 | 0.5 | 0,5 | exploração | ≥0, zero elimina bônus | base |
| BANDIT_BETA --bandit-beta | β | 0,75 | 0.75 | 0,75 | limiar | [0,1], maior restringe bônus binário | base |
| REWARD_WEIGHTS --reward-weights | w | 0,75 / 0,05 / 0,2 | 0.6 0.1 0.3 | 60% / 10% / 30% | acurácia, energia, tempo | não negativos, soma 1 | base |
| REWARD_VALIDATION_FRACTION --reward-validation-fraction | v | 0 | 0.2 | 0,2 | reserva local | (0,1) em v3, reduz massa de agregação | cliente base |
| ROUND_TIMEOUT --pruning-round-timeout | — | ausente → 180 s | 180 | sem corte | prazo | positivo mesmo se ignorado | base |
| WAIT_FOR_ALL --wait-for-all | — | falso | 1 | verdadeiro | sincronização | zera descarte e desliga seleção temporal, 0 reativa prazo | base |
| --aligned-comparison | — | falso | presente | sim | alinhar métodos | agenda por s+t | base |
| --detailed-evaluation | — | falso | presente | sim | confusão | passagem adicional de teste global | servidor |
| --record-resources | — | falso | só FedAvg | ausente no HeraFL | telemetria FedAvg | v3 já registra custos | main |
| --hera-semantic | — | falso | presente | presente | ativar extensão em parameters | v3 controla coleta separadamente | main |
| HERA_COMMUNICATION --hera-communication | — | parameters | prototypes | v3 | despacho | escolhe ciclo completo | HERAFL.__new__ |
| HERA_SEMANTIC_POLICY --hera-semantic-policy | — | linucb | linucb | linucb | regra de escore | heuristic ou legacy como alternativas | política |
| HERA_PROTOTYPE_POLICY --hera-prototype-policy | — | resources | semantic | semantic | contexto | resources usa sete atributos | servidor |
| HERA_PROTOTYPE_KIND --hera-prototype-kind | — | relational | relational | relational | banco | simple remove relações | protocolo |
| HERA_CLIENT_STORAGE --hera-client-storage | — | memory | memory | RAM da CPU | cache | disk troca memória por E/S | cliente |
| HERA_ALIGN_WEIGHT --hera-align-weight | λalign | 1 | 1 | 0 | MSE simples | só simple | servidor |
| HERA_GLOBAL_ALIGN_WEIGHT --hera-global-align-weight | λglobal | 0 | 1 se parameters | ausente, 0 | distância normalizada | só parameters | HERAFL |
| HERA_RPCL_WEIGHT --hera-rpcl-weight | λRPCL | None → 1 relacional, 0 demais | 1 | 1 | contraste | zero evita negativos | cliente |
| HERA_CPDR_WEIGHT --hera-cpdr-weight | λCPDR | None → 1 relacional, 0 demais | 1 | 1 | MSE bruta | zero remove contribuição | cliente |
| PLOT_SAMPLES --plot-samples | — | 0 | 2000 | alvo 2.000 | embeddings | ≥0, zero desliga | main |
| COMPARE | — | — | 1 | sim | gráficos entre métodos | 0 mantém exportação individual | shell |
| --compare-only | — | — | ausente | não | recuperar gráficos | primeiro argumento, usa --dataset, --algorithms e --goal ou --latest | shell |

A lista literal de retenções é `0.5 0.5555555555555556 0.6111111111111112 0.6666666666666666 0.7222222222222222 0.7777777777777778 0.8333333333333333 0.8888888888888888 0.9444444444444444 1.0`. A retenção indica largura, não porcentagem de parâmetros removidos. Pesos ativos de perdas devem ser finitos e não negativos.

## Controles herdados ou disponíveis por argumento adicional

O script omite as opções abaixo. Na ausência de sobrescrita o valor efetivo é o padrão indicado.

| Opção | Padrão | Efeito e consumidor |
|---|---|---|
| -pv, -t | 0, 1 | main executa índices no intervalo semiaberto, soma índice à semente |
| -rjr, -cdr | falso, 0 | base sorteia tamanho opcional e descarta fração em [0,1) se não aguardar todos |
| -ts, -tth | falso, 10000 | corte adicional em segundos, desativado por espera total |
| -ld, -ldg | falso, 0,99 | cliente base aplica decaimento por participação |
| -ab, -tc | falso, 100 | servidor verifica distância ao melhor ponto de teste em número de avaliações |
| -fs | 0 | sem restrição few-shot na leitura |
| --client-profiles | ausente | base aceita JSON de substituições por ID |
| --bandit-alpha-strategy | binary | bônus binário ou proportional |
| --hera-semantic-features | H,U,D,Q | subconjunto separado por vírgulas em history_context |
| --hera-semantic-max-age | 5 | idade máxima em rodadas, zero impede histórico anterior e banco anterior |
| --hera-semantic-warmup-rounds | 1 | primeiras rodadas sem banco de entrada e com controle básico |
| --hera-semantic-temperature | 0,05 | τ positiva, reduzir concentra logits de RPCL |
| --hera-semantic-neighbors | 1 | inteiro não negativo, sem uso no banco v3 |
| --hera-semantic-memory-limit, --hera-semantic-time-limit | ausentes | filtros positivos por braço em bytes e segundos estimados |
| --hera-semantic-shuffle | falso | permuta protótipos e relações na cópia por rodada |
| --hera-heuristic-weight, --hera-heuristic-cost-weight | 0,6 e 0,1 | personalizáveis em parameters, v3 chama enable com padrões internos |
| --hera-semantic-reward-weight, --hera-semantic-reward-time-scale | 0 e 60 s | v3 rejeita peso não nulo e ignora escala. Em parameters combina recompensa com qualidade menos tempo normalizado saturado |
| --hera-local-only | falso | requer prototypes, resources e ausência de limites |
| --hera-state-dir | ausente | cache temporário sob tmp/ se disk |
| --hera-checkpoint-every | 0 | inteiro ≥0, zero desativa gerações periódicas |
| --hera-keep-checkpoints | falso | preserva gerações e cria uma final |
| --hera-resume | ausente | diretório de checkpoint v3 confiável |

`--compare-only` usa o GOAL fornecido antes de gerar qualquer nome automático. Os argumentos adicionais nesse modo vão ao comparador. `DATA_PROTOCOL`, `FEDSC_ALPHA`, `FEDSC_IMB_FACTOR`, `FEDSC_SEED` e `STRAGGLER_PREDICTOR` não são lidos pelo script atual. A concentração Dirichlet nativa de 0,1 é independente de BANDIT_ALPHA.
