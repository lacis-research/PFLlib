# HeraFL v3 em execução

[Índice](herafl.md) · [Equações](herafl/matematica.md) · [Configuração](herafl/parametros.md) · [Reprodução](herafl/experimentos.md) · [Auditoria](herafl/revisao.md)

## Fluxograma do algoritmo

[Fluxograma e explicação dos módulos](herafl/modulos.md) · [Ampliar figura](herafl/fluxograma.svg)

![Ciclo de treinamento do HeraFL](herafl/fluxograma.svg)

## Arquitetura e despacho

O [script](../start.sh) executa três processos de treinamento em sequência. Aqui acompanhamos o primeiro. Em [main.run](../system/main.py), `HERAFL(args,i)` passa por [HERAFL.__new__](../system/flcore/servers/serverherafl.py). Com `prototypes` o objeto real é [PrototypeHERAFL](../system/flcore/servers/serverheraprototype.py). Seu construtor chama diretamente `FedLoad.__init__` e seu próprio `train` controla as rodadas.

```mermaid
flowchart TD
  A[start.sh] --> B[prepare_dataset.py]
  B --> C[NPZ e config.json]
  A --> D[main.run]
  D --> E[HERAFL.__new__]
  E -->|prototypes| F[PrototypeHERAFL.train]
  E -->|parameters| G[FedLoad.train com HERAFL]
  F --> H[SemanticLinUCB e LinUCBBandit]
  F --> I[clientHERAPrototype]
  I --> J[clientFedLoad e Client]
  C --> J
  F --> K[prototype_protocol e pruning]
  I --> K
  F --> L[Resultados e checkpoints]
```

| Origem | Responsabilidade e interface |
|---|---|
| PFLlib | [Server](../system/flcore/servers/serverbase.py) guarda modelo, argumentos e séries, cria clientes com `set_clients` e verifica a parada. [Client](../system/flcore/clients/clientbase.py) fornece CE, carregadores e métricas. [data_utils](../system/utils/data_utils.py) lê NPZ e converte imagens e rótulos. |
| Infraestrutura compartilhada | [FedLoad](../system/flcore/servers/serverfedload.py) valida parâmetros, define participantes, perfis, contextos e recompensa. [clientFedLoad](../system/flcore/clients/clientfedload.py) divide treino, instala otimizador, amostra recursos e mede validação e teste. |
| Controle | [profiles](../system/flcore/heterogeneity/profiles.py) gera perfis por ID. [LinUCBBandit](../system/flcore/heterogeneity/linucb_fedload.py) mantém uma regressão por retenção. [semantic](../system/flcore/heterogeneity/semantic.py) acrescenta histórico, indicadores, banco simples e matrizes de confusão. |
| Colaboração v3 | [Cliente](../system/flcore/clients/clientheraprototype.py) administra estados e executa `exchange`. [prototype_protocol](../system/flcore/heterogeneity/prototype_protocol.py) codifica mensagens, verifica respostas, calcula perdas, referências e custos. [pruning](../system/flcore/heterogeneity/pruning.py) recorta tensores e agrega pelas coordenadas originais. |
| Rede | [FedAvgCNN e DNN](../system/flcore/trainmodel/models.py) e [VGG](../system/flcore/trainmodel/vgg.py) expõem `forward_with_features` e `fc.in_features`. O protocolo recusa BatchNorm. |

Na CNN do MNIST, cada bloco aplica convolução 5×5 sem padding, ReLU e max pooling 2×2. A imagem 1×28×28 passa a 32×12×12 e 64×4×4. A camada densa recebe 1.024 valores e produz 512 após ReLU. A cabeça linear gera dez logits. Com retenção 0,5 restam 16 e 32 canais, 512 entradas densas e a mesma saída semântica de 512 dimensões. A heterogeneidade é de largura e de histórico por cliente. O modelo avaliado ao fim da rodada é compartilhado.

## Algoritmo principal

```mermaid
flowchart TD
  A[Ativar pfllib e normalizar argumentos] --> B{Somente comparar?}
  B -->|Sim| C[plot_comparison]
  B -->|Não| D[Validar e preparar partições]
  D --> E[Instanciar rede e servidor do método]
  E --> F[Inicializar ou restaurar]
  F --> G{Há rodada e sem parada?}
  G -->|Sim| H[Sortear e atribuir retenções]
  H --> I[Executar clientes viáveis e classificar respostas]
  I --> J[Atualizar políticas e agregar pesos e banco]
  J --> K{Rodada de avaliação?}
  K -->|Sim| L[Avaliar em todos os clientes]
  K -->|Não| M[Registrar e verificar checkpoint e parada]
  L --> M
  M --> G
  G -->|Não| N[Exportar e limpar estado temporário]
  N --> O[Embeddings e resumo da execução]
  O --> P{Outro método?}
  P -->|Sim| E
  P -->|Não| Q{COMPARE ativo?}
  Q -->|Sim| C
  Q -->|Não| R[Fim]
```

```text
Para cada execução i em [prev, times):
    semear Torch, NumPy e Python com s = policy_seed + i
    construir rede, servidor, clientes e perfis
    calcular amostras úteis após validação e contextos iniciais
    distribuir cópia integral inicial a todos, salvo na retomada
    medir bytes de cada largura por poda em CPU
    iniciar banco vazio e políticas ou restaurar checkpoint compatível
    para t de current_round + 1 até T inclusive:
        executar Rodada(t)
        se intervalo de checkpoint positivo divide t: salvar geração
        se auto_break e check_done(acurácias, top_cnt): sair
    salvar resultados e gráficos
    se solicitado: salvar checkpoint final
    limpar cache e, salvo preservação, checkpoints desta execução
    se houver modelo compatível e limite positivo: exportar embeddings
resumir máximos de teste das execuções
```

**Rodada 1.** Não há banco nem histórico. A política usa o controle de recursos e a perda é CE. A distribuição inicial aos 30 clientes é adicional aos seis downloads de treino. Os primeiros dados semânticos aceitos produzem o banco 1.

**Rodadas 2 a 99.** O banco disponível pode regularizar até um estreante. A escolha semântica exige histórico próprio válido. Por exemplo, na segunda rodada um estreante usa a política de recursos e pode treinar com RPCL e CPDR. Um participante da primeira pode usar H, U e Q, mas ainda não mediu D contra um banco anterior.

**Rodada 100.** Repete a mesma ordem, inclusive a construção do banco. Não há avaliação extra fora da cadência. Com intervalo 3 o último ponto seria 99, embora os pesos exportados sejam os da rodada 100. No padrão a parada automática está desligada.

## Procedimento do servidor

```mermaid
sequenceDiagram
  participant S as Servidor
  participant P as Política
  participant C as Cliente selecionado
  participant T as Todos os clientes
  S->>T: Inicialização única em execução nova
  loop Rodada
    S->>P: Contextos anteriores e custos por braço
    P-->>S: Atribuições antes de qualquer treino
    loop Cada cliente viável
      S->>C: Pesos globais, referência, retenção, opções e sementes
      C-->>S: Submodelo, médias por classe e telemetria
      opt Rodada de avaliação
        S->>C: Medir teste local no simulador
      end
      S->>S: Validar mensagem e verificar aceite
    end
    S->>P: Recompensas dos aceitos e contextos da decisão
    S->>S: Agregar parâmetros e construir referências
    opt Rodada de avaliação
      S->>T: Disponibilizar modelo global agregado
      T-->>S: Métricas e matrizes de confusão
    end
  end
```

```text
Rodada(t):
    S ← amostra ordenada sem reposição com Random(s+t)
    X ← cópias dos contextos de S enriquecidas com history_context
    R ← snapshot do banco anterior
    pendentes ← lista vazia
    para i em S, na ordem sorteada:
        estimar custos por braço e filtrar por memória e tempo
        escolher a_i usando X_i, pendentes e custos
        se viável: anexar a_i a pendentes
    ativos ← amostra de S de tamanho piso((1-drop) × tamanho de S), Random(s+t)
    para i em S:
        criar relatório com status infeasible
        se sem braço: continuar
        resposta ← Cliente(i, t, a_i, R, pesos globais)
        se t múltiplo de eval_gap: medir teste do submodelo local
        decodificar, conferir protocolo, identidade, suporte e vetores
        calcular custos, atualizar contexto de recursos e medir acurácia de validação
        se inativo: marcar dropped
        senão se tempo excede prazo efetivo: marcar timeout
        senão:
            marcar accepted e guardar payload
            repetir a poda global em CPU, carregar pesos recebidos estritamente
            guardar submodelo, coordenadas e tamanho útil de treino
    calcular tempo médio entre aceitos
    para cada aceito: calcular recompensa e atualizar política(s) com X_i
    anexar energias aceitas aos históricos por braço
    agregar submodelos, reconstruir banco, atualizar histórico semântico dos aceitos
    se t múltiplo de eval_gap: avaliar modelo agregado em todos
    anexar relatório e duração ao histórico
```

`snapshot` copia o banco e o esvazia para uso nesta rodada durante o aquecimento ou se a idade exceder o limite. O embaralhamento opcional permuta as classes de protótipos e relações juntas com s+t. A cópia original continua disponível se a rodada ficar sem aceites. A simulação é sequencial. O prazo classifica respostas já calculadas. Mensagens inválidas podem interromper a execução.

## Procedimento do cliente

```mermaid
flowchart TD
  A[Carregar estado e validar pedido] --> B[Copiar pesos globais e zerar momentos]
  B --> C[Podar em CPU e instalar otimizador]
  C --> D[Semear e amostrar recursos]
  D --> E[Forward do lote e CE]
  E --> F{Referência e pesos ativos?}
  F -->|Sim| G[Calcular termos semânticos]
  F -->|Não| H[Backward e passo]
  G --> H
  H --> I{Última época?}
  I -->|Sim| J[Acumular características do forward]
  I -->|Não| K{Mais lotes ou épocas?}
  J --> K
  K -->|Sim| E
  K -->|Não| L[Extrair indicadores em modo de avaliação]
  L --> M[Substituir médias, validar e gravar estado local]
  M --> N[Serializar resposta]
```

```text
Cliente(i,t,a,R,W):
    validar pedido e dimensão, carregar W no master e limpar momentos
    instalar submodelo e coordenadas, mover para dispositivo
    semear Torch e NumPy com s+tK+i e gerador de sistema com [s,t,i]
    amostrar estado, embaralhar treino útil, manter lote parcial
    para época de 1 a E:
        para lote (x,y):
            zerar gradientes e obter logits e z em modo treino
            calcular CE e, se habilitados, MSE e termo contrastivo com R fixo
            retropropagar perda total e atualizar parâmetros
            se época E: acumular z destacado e contagens por rótulo
            acumular diagnósticos ponderados pelo tamanho do lote
        registrar médias e tempos
    extrair H,U,D,Q em nova passagem sem embaralhar pelo treino útil
    substituir protótipos extraídos pelas médias acumuladas da época E
    medir acertos na validação
    copiar parâmetros e momentos ativos ao master em CPU, liberar otimizador
    retornar estado podado, payload e telemetria
```

O temporizador `backward_step_seconds` inclui a coleta da última época. A nova passagem de `extract` mede o estado final da rede. As médias transmitidas misturam passos da última época e, em redes com dropout, ativações de treino.

## Agregação e estados

```mermaid
flowchart TD
  A[Respostas aceitas] --> B{Conjunto vazio?}
  B -->|Sim| C[Manter pesos e banco com sua data]
  B -->|Não| D[Somar valores e massas por coordenada]
  D --> E[Dividir onde há cobertura e preservar as demais]
  E --> F{Tipo de banco}
  F -->|simple| G[Médias ponderadas por suporte da classe]
  F -->|relational| H[Calcular discrepâncias e pesos]
  H --> I{Soma de discrepâncias positiva?}
  I -->|Não| J[Erro explícito]
  I -->|Sim| K[Ponderar listas por posição e somar]
  G --> L[Publicar banco e atualizar históricos]
  K --> L
```

```mermaid
flowchart LR
  A[Pesos anteriores] --> B[Poda e treino]
  C[Banco anterior válido] --> B
  D[Histórico aceito por ID] --> E[Escolha de retenção]
  F[Últimos recursos observados] --> E
  G[Regressões e energias anteriores] --> E
  E --> B
  B --> H[Cache e recursos mesmo se rejeitado]
  B --> I[Respostas aceitas]
  I --> J[Pesos e banco seguintes]
  I --> K[Indicadores, regressões e energias seguintes]
  H --> M[Contexto futuro de recursos]
  J --> N[Próxima participação]
  K --> N
  M --> N
```

`resident` lê e descarrega tensores por cliente no modo disco. Na avaliação global, `evaluate` troca temporariamente a referência `client.model` pelo modelo compartilhado, usa `eval` e restaura a referência em `finally`. No treino colaborativo, `initialize_local` copia o modelo, `index_select` materializa os recortes e `decode` copia os vetores. A referência compartilhada inicial de `FedLoad` é substituída. Não se identificou atualização simultânea dos pesos globais por gradientes locais.

## Desvios do ciclo principal

- `resources` restringe o LinUCB básico aos braços viáveis. Continua havendo extração e troca semântica. `simple` usa `build_bank` e alinhamento MSE, sem relações.
- `local_only` requer `resources` e ausência dos filtros. Em vez de atribuir no servidor, `local_round` já treina na primeira passagem por S. O cliente escolhe com sua própria política, mantém mestre e momentos, usa CE, compara energia com sua média por braço e tempo com a participação anterior, atualiza localmente e devolve um registro para análise. A segunda passagem aceita esses registros sem prazo. Não há agregação de pesos, nem banco aprendido. A avaliação usa os últimos modelos locais, inclusive dos ausentes.
- `parameters` segue `FedLoad.train` com `HERAFL.assign_submodel`, [clientHERAFL.training_loss](../system/flcore/clients/clientherafl.py) e `after_aggregation`. O servidor entrega submodelos, usa banco simples e pode somar à CE a média das distâncias quadráticas entre representações e alvos normalizados nas amostras cobertas. A versão com validação positiva separa a recompensa do diagnóstico de classes vistas e ausentes. Esse caminho não executa o protocolo v3.
