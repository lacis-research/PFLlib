# Reprodução, avaliação e resultados

[Fluxograma e explicação dos módulos](modulos.md) · [Índice](../herafl.md) · [Argumentos](parametros.md) · [Limites da análise](revisao.md) · [Protótipos](prototipos.md)

## Dados de entrada

O [preparador](../../tools/prepare_dataset.py) carrega o gerador nativo e compara quantidade de clientes, cenário, balanceamento, partição, concentração e tamanho de lote do gerador. Verifica NPZ de treino e teste por ID, tamanhos, rótulos e número de classes. Pode reconstruir arquivos ausentes ou inválidos. Se já houver metadados incompatíveis no diretório nomeado, interrompe. Essa inspeção não prova identidade de conteúdo. Arquive hashes dos NPZ e o `config.json`.

Na geração, [generate_MNIST](../../dataset/generate_MNIST.py) semeia Python e NumPy com 1, converte as imagens em tensores, normaliza com média e desvio 0,5 e reúne treino e teste originais. [separate_data](../../dataset/utils/dataset_utils.py) embaralha índices de cada classe e sorteia proporções Dirichlet simétricas com concentração 0,1. Zera a fração de clientes que já alcançaram a média de tamanho, renormaliza e corta nos índices cumulativos inteiros. Repete a alocação até o menor cliente atingir o mínimo, aqui 40 exemplos, calculado com lote nativo 10. O ramo `dir` não usa `balance` para impor quantidades iguais.

`split_data` separa aleatoriamente 75% de treino e o restante de teste por cliente, sem estratificação. Logo o teste federado não corresponde ao teste oficial MNIST. [`_split_train_data`](../../system/flcore/clients/clientfedload.py) permuta o treino nativo de tamanho $N_i$ com `default_rng(policy_seed + id)`. Reserva os primeiros $\max(1,\lfloor v N_i\rfloor)$ para validação, exige treino restante e usa esse restante para gradientes, protótipos, indicadores e massa de agregação. A reserva é estável entre rodadas e repetições com a mesma semente.

Na partição local `MNIST_non-iid_balance_K30_dir` foram contados 52.490 exemplos de treino nativo e 17.510 de teste. A reserva de 10.486 deixa 42.004 para otimização. Esses números dependem dos arquivos locais.

## Execução

Use Bash a partir da raiz, Conda com o ambiente `pfllib` e as dependências do [ambiente do projeto](../../env_cuda_latest.yaml). O gerador pode baixar MNIST na primeira preparação. O script ativa o ambiente e muda para `system/` antes de chamar Python. Registre revisão Git, alterações locais, variáveis, argumentos, versões de Python, PyTorch, NumPy, scikit-learn, CUDA, hardware e hashes da partição. A revisão local tinha 30 clientes onde o script versionado tinha 10.

```bash
# Fixar população mesmo em checkout com outro padrão
DATASET=mnist SCENARIO=non-iid NUM_CLIENTS=30 MODEL=cnn \
NUM_ROUNDS=100 SELECTION_FRACTION=.2 LOCAL_EPOCHS=10 BATCH_SIZE=64 \
ALGORITHMS="HERAFL FedLoad FedAvg" ./start.sh

# Verificação breve em cópia com a partição preparada
ALGORITHMS=HERAFL DEVICE=cpu NUM_CLIENTS=30 NUM_ROUNDS=2 \
LOCAL_EPOCHS=1 COMPARE=0 bash start.sh

# Ablação local independente
ALGORITHMS=HERAFL HERA_PROTOTYPE_POLICY=resources COMPARE=0 \
./start.sh --hera-local-only

# Apenas recriar a comparação mais recente
NUM_CLIENTS=30 ./start.sh --compare-only
```

Para selecionar uma execução específica, defina `GOAL` também na recuperação. O comparador tenta usar a pasta composta se houver `config.json`. O script aborta em falhas de treino. Se apenas a comparação falhar, preserva o que foi exportado e retorna código 1. `COMPARE=0` desativa a chamada final, mantendo gráficos internos do HeraFL.

## Como interpretar os artefatos

[`save_results`](../../system/flcore/servers/serverheraprototype.py) usa `results/herafl/<data>_prototypes_<tipo>_<experimento>_run<i>/`, horário de Belém.

| Arquivo | Leitura recomendada |
|---|---|
| `config.json` | Verificar protocolo, variante, opções efetivas, metadados da partição e armazenamento. A assinatura omite dispositivo e horizonte, entre outros campos. |
| `*_policy.json` | Uma entrada por rodada. Comparar `selection_context`, `alpha_info.fallback`, `retention`, `status`, `round_stats`, `reward_components`, `semantic_payload` e `loss_diagnostics`. `accuracy` do cliente é validação. `local_test` é diagnóstico pré-agregação do submodelo, inclusive se rejeitado. |
| `*.h5` | Associar cada posição a `eval_rounds`. Ler `evaluation_type` antes de comparar `rs_test_acc` com `rs_local_test_acc`. As séries de treino, AUC e dispersão acompanham as avaliações. |
| `global_model.pt` | Estado final da rede global, sem histórico de política. Ausente no controle local. |
| `plots/` | [comparison_metrics](../../tools/comparison_metrics.py) produz custos e diagnósticos locais. [plot_comparison](../../tools/plot_comparison.py) também gera curvas globais. |
| `embeddings.npz` | Após `train`, [main](../../system/main.py) usa [save_embeddings](../../system/flcore/heterogeneity/fedsc_diagnostics.py) com cota de teste arredondada por cliente proporcional ao tamanho. O total pode diferir do solicitado. |

Para [`evaluate`](../../system/flcore/servers/serverheraprototype.py), sejam $m_i$ os tamanhos de teste, $c_i$ os acertos e $a_i$ as micro-AUC locais calculadas por [`Client.test_metrics`](../../system/flcore/clients/clientbase.py) sobre saídas diretas e rótulos binarizados. Com $\ell_{ij}$ igual à CE de treino em modo de avaliação,

$$
Acc=\frac{\sum_i c_i}{\sum_i m_i},\quad
AUC=\frac{\sum_i m_i a_i}{\sum_i m_i},\quad
L_{treino}=\frac{\sum_i\sum_{j\in D_i}\ell_{ij}}{\sum_i n_i}.
$$

Essa AUC é média de AUCs, diferente do cálculo sobre exemplos reunidos. Os desvios são populacionais sem ponderação por cliente. Há média, mediana e percentil 10 das acurácias individuais. [`summarize_confusion`](../../system/flcore/heterogeneity/semantic.py) calcula recall por classe, acurácia balanceada e F1 macro sobre classes com suporte, por cliente e após somar matrizes. A loss global exclui regularizadores. O diagnóstico local de teste usa softmax para AUC e CE de teste para loss.

A duração `round_wall_time` inclui processamento sequencial até o registro, sem checkpoint posterior. O tempo modelado individual usa computação medida e transferência estimada. A avaliação calcula bytes teóricos do modelo completo por cliente e bytes da resposta codificada. O acesso aos pesos durante avaliação ocorre no mesmo processo.

[`average_data`](../../system/utils/result_utils.py) resume a média e o desvio dos máximos de teste por execução. Para avaliação científica, registre também o ponto final ou uma rodada escolhida por validação independente. Não selecione hiperparâmetros pelo melhor resultado de teste.

## Retomada

Use `ALGORITHMS=HERAFL ./start.sh --hera-checkpoint-every 10 --hera-keep-checkpoints`. Para continuar, passe `--hera-resume /caminho/absoluto/checkpoint` com os mesmos argumentos de treinamento e `NUM_ROUNDS` igual ao horizonte total desejado. O servidor resolve `latest.json` ou aceita uma geração direta. Valida protocolo, assinatura, classe e formas. Restaura modelo, banco, históricos, política, relatórios, estados de clientes e geradores aleatórios. Reinicia em $t+1$. A assinatura não compara o conteúdo dos NPZ. Use apenas checkpoints locais confiáveis.

Cada geração escreve arquivos por cliente, `server.pt` e publica o ponteiro ao final. Com `disk` tenta criar links físicos para os tensores locais e pode copiar em caso de incompatibilidade. Sem preservação, o servidor remove as gerações da execução após a exportação interna. A extração de embeddings e o resumo de `main.py` ocorrem depois dessa limpeza.

## Verificação curta de 16/12/2026

Execução isolada em CPU, uma época por rodada, `GOAL=auditoria`, duas rodadas e demais opções do segundo comando. A cópia reutilizou os 30 pares de NPZ locais. Não houve treinamento dos comparadores.

| Rodada | IDs em ordem | Aceites | Acurácia global | CE de treino | AUC |
|---|---|---|---|---|---|
| 1 | 1, 9, 22, 24, 4, 14 | 6 | 10,13% | 2,3309 | 0,4984 |
| 2 | 13, 16, 17, 22, 3, 5 | 6 | 12,70% | 2,3070 | 0,5111 |

Na rodada 1, RPCL e CPDR foram zero. Na segunda, os seis usaram ambas, mas apenas o cliente 22 tinha `fallback=false`. Ele treinou com 984 exemplos, retenção 0,8333, CPDR 0,0137 e RPCL 5,4334. A conferência independente reproduziu as contagens por classe após a reserva, a soma das perdas e a recompensa nas 12 respostas, além das acurácias JSON/HDF5. A exportação incluiu nove PNG, pesos e embeddings. O ensaio verifica integração e não estima convergência.
