# Como os módulos do HeraFL trabalham juntos

[Índice](../herafl.md) · [Abrir figura ampliada](fluxograma.svg) · [Pseudocódigos](../herafl_execution_flow.md) · [Equações](matematica.md) · [Protótipos](prototipos.md)

O servidor decide **quem participa** e **qual fração da rede cada participante treina**. Cada cliente devolve dois produtos do treinamento. Os pesos atualizam o classificador global. Os protótipos representam as classes no espaço de características e orientam o treinamento seguinte. Uma terceira saída, a telemetria, ajuda o servidor a escolher a largura da rede nas próximas participações.

![Fluxograma do HeraFL com as decisões por cliente e por rodada](fluxograma.svg)

A seta interna repete o processamento dos participantes. A externa começa outra rodada com os pesos e o banco atualizados. As dez etapas representam o caminho colaborativo padrão de [start.sh](../../start.sh). Os números abaixo remetem à figura.

## 1. Preparação e inicialização

[prepare_dataset.py](../../tools/prepare_dataset.py) recebe cenário, base e número de clientes. Verifica ou gera as partições e retorna quantidade de clientes, classes e nome do diretório. [main.run](../../system/main.py) usa esses valores para construir a rede. [HERAFL.__new__](../../system/flcore/servers/serverherafl.py) escolhe [PrototypeHERAFL](../../system/flcore/servers/serverheraprototype.py) quando a comunicação é `prototypes`.

O construtor de [FedLoad](../../system/flcore/servers/serverfedload.py) cria clientes, perfis e contextos. [clientFedLoad._split_train_data](../../system/flcore/clients/clientfedload.py) reserva validação dentro do treino. O servidor distribui o modelo inicial e calcula o tamanho de cada largura permitida. A saída é uma rede global, um estado por cliente e um banco de protótipos inicialmente vazio. Uma retomada restaura esses estados do checkpoint.

## 2. Seleção e referência da rodada

[`select_clients`](../../system/flcore/servers/serverfedload.py) sorteia os IDs sem reposição. [`prepare_contexts` e `snapshot`](../../system/flcore/servers/serverheraprototype.py) recuperam as observações anteriores e copiam o banco disponível. O aquecimento e o limite de idade podem tornar essa cópia vazia.

Os participantes recebem a mesma versão global. Mesmo que o primeiro cliente termine cedo, sua resposta só poderá afetar o treino dos demais a partir da próxima rodada.

## 3. Política de retenção

Uma largura permitida é chamada de **braço** do LinUCB. O braço 0,5 conserva aproximadamente metade dos canais elegíveis. A redução do número total de parâmetros depende da arquitetura.

| Módulo | O que recebe | O que produz |
|---|---|---|
| [profiles.py](../../system/flcore/heterogeneity/profiles.py) e [`get_context`](../../system/flcore/clients/clientfedload.py) | Perfil, tamanho do treino, banda e últimas medições | Sete atributos de recursos |
| [`history_context`](../../system/flcore/heterogeneity/semantic.py) | Último envio aceito do cliente e idade | Indicadores semânticos, máscaras de validade e cobertura |
| [`choose_retention`](../../system/flcore/servers/serverheraprototype.py) | Custos por largura, contexto e atribuições anteriores da rodada | Braços viáveis, escolha e diagnóstico |
| [LinUCBBandit](../../system/flcore/heterogeneity/linucb_fedload.py) e [SemanticLinUCB](../../system/flcore/heterogeneity/semantic.py) | Contexto e regressões acumuladas por braço | Pontuação que combina recompensa prevista e bônus de exploração |

O servidor conclui todas as escolhas antes do primeiro treino. Na ausência de histórico semântico válido, a política usa os recursos. Isso permite que um estreante use a referência global na perda mesmo sem histórico próprio para escolher a largura.

## 4. Despacho e viabilidade

[`PrototypeHERAFL.train`](../../system/flcore/servers/serverheraprototype.py#L242) percorre as atribuições. Sem braço viável, registra `infeasible` e passa ao próximo cliente. Os limites opcionais de tempo e memória estão desativados por padrão.

Para um braço viável, `request` empacota pesos globais completos, referência, opções de perda, retenção e sementes. [`encode` e `decode`](../../system/flcore/heterogeneity/prototype_protocol.py) convertem tensores em mensagens JSON com dados float32 em base64. O tamanho da mensagem entra no cálculo de comunicação.

## 5. Poda, representação e treinamento

[`clientHERAPrototype.exchange`](../../system/flcore/clients/clientheraprototype.py) substitui os pesos locais pelos globais, limpa os momentos do otimizador e chama `install_local`. [`prune_model`](../../system/flcore/heterogeneity/pruning.py) seleciona canais por magnitude e devolve o submodelo e o mapa que localiza cada parâmetro na rede completa.

Na [CNN](../../system/flcore/trainmodel/models.py), `forward_with_features` retorna logits para classificação e um vetor de 512 características por imagem. Essa dimensão permanece fixa mesmo quando os canais são podados. Assim clientes com larguras diferentes podem compartilhar vetores por classe.

[`semantic_losses`](../../system/flcore/heterogeneity/prototype_protocol.py) fornece os termos complementares à entropia cruzada.

| Termo | Função durante o treino |
|---|---|
| CE | Ajusta os logits ao rótulo observado. Funciona desde a primeira rodada. |
| CPDR | Penaliza a distância quadrática média entre a representação bruta e o protótipo consistente da classe. |
| RPCL | Compara a representação normalizada ao positivo médio da classe e ao conjunto de negativos compartilhado pelo lote. |

Sem referência, os dois últimos termos valem zero. O cliente retropropaga a soma ponderada e atualiza o submodelo a cada lote.

## 6. Protótipos, indicadores e validação

Há duas medições diferentes no [cliente](../../system/flcore/clients/clientheraprototype.py). Durante a última época, ele acumula as características de cada classe obtidas antes do passo de atualização de cada lote. Essas médias são os protótipos enviados. Depois do treino, [`extract`](../../system/flcore/heterogeneity/semantic.py) percorre os dados novamente com os pesos finais e calcula os indicadores da política.

| Indicador | Pergunta respondida |
|---|---|
| H | Como os exemplos se distribuem entre as classes locais? |
| U | Quanta incerteza há nas probabilidades previstas? |
| D | Quanto as médias locais divergem das referências disponíveis para as mesmas classes? |
| Q | Quanto as representações se concentram em torno das médias de suas classes? |

`local_accuracy_metrics` mede acertos na validação reservada. `commit_local` grava o estado local em CPU. A resposta reúne `state` com os pesos podados, `payload` com vetores, contagens e indicadores, e `telemetry` com tempos, recursos, perdas e validação.

## 7. Aceitação e custos

[`read_payload`](../../system/flcore/heterogeneity/prototype_protocol.py) verifica identidade, rodada, dimensões e suporte. `resource_stats` combina tempos medidos com transferência e energia estimadas. O servidor atualiza o contexto de recursos mesmo quando uma resposta é rejeitada.

Uma resposta válida pode ser aceita, descartada por simulação ou rejeitada por atraso. Com `WAIT_FOR_ALL=1`, os dois últimos filtros ficam desligados. O teste local, quando programado, mede o submodelo antes da agregação. A recompensa usa a validação.

## 8. Aprendizado do servidor e agregação

O servidor usa as respostas aceitas em três operações, nesta ordem.

1. [`calculate_reward`](../../system/flcore/servers/serverfedload.py) combina acurácia de validação e proximidade às referências de energia e tempo. `update` ajusta as regressões do braço com o contexto utilizado na escolha. Depois o servidor registra as energias da rodada.
2. [`aggregate_submodels`](../../system/flcore/heterogeneity/pruning.py) usa os mapas de coordenadas reconstruídos pelo servidor. Se dois clientes treinaram uma coordenada, seus valores são ponderados pelos tamanhos úteis de treino. Se apenas um a treinou, seu valor é adotado. Sem cobertura, permanece o valor global anterior.
3. [`build_reference`](../../system/flcore/heterogeneity/prototype_protocol.py) reúne vetores por classe. No modo relacional, pondera as listas por posição e soma as linhas para obter o alvo consistente. O servidor também guarda o último envio aceito de cada cliente. A [auditoria](revisao.md) mostra como classes ausentes afetam essa ponderação.

Sem respostas aceitas, o servidor conserva os pesos e a data do banco anterior. A idade continua aumentando e pode impedir o uso futuro dessa referência.

## 9. Avaliação e continuidade

[`evaluate`](../../system/flcore/servers/serverheraprototype.py#L186) disponibiliza o modelo global agregado a todos os clientes, inclusive aos ausentes do treino. [`evaluate_local`](../../system/flcore/clients/clientheraprototype.py) mede teste e CE de treino e devolve a matriz de confusão quando solicitada. O servidor registra a rodada, salva um checkpoint se programado e verifica a parada. Sem parada, volta à etapa 2.

## 10. Exportação e leitura dos resultados

[`save_results`](../../system/flcore/servers/serverheraprototype.py#L475) grava configuração, relatórios JSON, séries HDF5, pesos globais e gráficos. O servidor limpa os estados temporários conforme a política de preservação. [main.py](../../system/main.py) pode então extrair embeddings e resumir as execuções. O [comparador](../../tools/plot_comparison.py) reúne os métodos após o término dos processos.

### Exemplo para acompanhar no relatório

Na [execução de duas rodadas](experimentos.md), os clientes 13 e 22 receberam o mesmo banco na segunda rodada. O cliente 13 estreava e usou apenas recursos na etapa 3. O cliente 22 já havia participado e usou também seu histórico. Na etapa 5, **ambos treinaram com CE, RPCL e CPDR**. Para conferir essa diferença no arquivo `*_policy.json`, compare `clients[].alpha_info.fallback` com `clients[].loss_diagnostics` da mesma rodada.
