# Protótipos no HeraFL

[Índice](../herafl.md) · [Módulos](modulos.md) · [Formulação completa](matematica.md) · [Experimentos](experimentos.md)

Imagine que dois clientes aprendem a reconhecer o dígito 7. Um recebe principalmente setes com traço no meio e o outro, sem traço. Cada rede transforma suas imagens em vetores de características. **O protótipo local do 7 é a média desses vetores para as imagens rotuladas como 7 naquele cliente.** Ele resume como a rede representa a classe. A média perde informações sobre a variação entre exemplos, inclusive a existência de estilos distintos dentro de um mesmo cliente.

No HeraFL v3, o servidor reúne esses resumos por classe e devolve referências para o próximo treino. A rede continua classificando imagens pela cabeça linear. Os protótipos influenciam os pesos por meio da perda e fornecem informação para decisões futuras de poda. Uma vez exportado o modelo global, a classificação de uma imagem dispensa o banco.

## O caminho de uma classe entre duas rodadas

```mermaid
flowchart TD
    A[Imagens de treino com rótulo 7] --> B[Submodelo do cliente na rodada t]
    B --> C[Características antes da cabeça linear]
    C --> D[Última época — somar vetores e contar exemplos]
    D --> E[Média local do 7 e contagem]
    B --> F[Pesos treinados do submodelo]
    B --> G[Nova passagem com pesos finais]
    G --> H[Indicadores H, U, D e Q]
    E --> I{Resposta aceita?}
    F --> I
    H --> I
    I -->|Não| J[Manter registro local e custos]
    I -->|Sim| K[Servidor separa os três produtos]
    K -->|Pesos| L[Agregar coordenadas cobertas]
    K -->|Médias e contagens| M[Construir banco por classe]
    K -->|Indicadores| N[Atualizar histórico do cliente]
    M --> O[Linhas ponderadas para RPCL]
    M --> P[Soma das linhas para CPDR e divergência D]
    N --> Q[Escolher retenção na próxima participação]
    Q --> R[Próximo submodelo]
    L --> R
    O --> S[Treino seguinte com banco válido]
    P --> S
    R --> S
```

O desenho acompanha o modo `prototypes / relational / semantic` de [start.sh](../../start.sh). Há dois ritmos de atualização. O banco é compartilhado entre os participantes de uma rodada. O histórico semântico é individual e só muda quando o servidor aceita uma nova resposta daquele cliente.

## 1. De onde vem o vetor

Na [FedAvgCNN](../../system/flcore/trainmodel/models.py), `forward_with_features` devolve duas saídas para um lote de $B$ imagens do MNIST.

| Saída | Forma | Uso |
|---|---|---|
| `features` | $B\times512$ | Ativações após a ReLU da camada densa. Alimentam a cabeça linear, as perdas semânticas e a construção dos protótipos. |
| `logits` | $B\times10$ | Escores das dez classes. Alimentam a entropia cruzada e a classificação. |

Assim, um protótipo do 7 tem **512 valores**, um por componente da representação. O rótulo verdadeiro determina o grupo. Uma imagem de 7 classificada incorretamente como 1 ainda contribui para o protótipo do 7.

### Como a poda mantém os vetores compatíveis

[`prune_model`](../../system/flcore/heterogeneity/pruning.py#L77) recebe `preserve_representation=True`. Na CNN, um cliente com retenção 0,5 conserva 16 e 32 canais nas convoluções, enquanto outro com retenção 1 conserva 32 e 64. Ambos produzem vetores de 512 posições na mesma ordem. A poda muda quais sinais chegam à camada de representação.

A dimensão comum permite somar os vetores. A inicialização pelos mesmos pesos globais dá aos clientes um ponto de partida comum. A equivalência semântica de cada posição após os treinos locais é uma hipótese do mecanismo, sem garantia de que as redes aprendam representações idênticas.

## 2. Como o cliente constrói o protótipo

Em [`clientHERAPrototype.exchange`](../../system/flcore/clients/clientheraprototype.py#L158), o cliente começa com dois dicionários vazios, `prototype_sums` e `prototype_counts`. Só acumula valores na última época local. Para a classe $k$ presente no treino útil do cliente $i$,

$$
v_{ik}^{(t)}=\frac{1}{n_{ik}}\sum_{j:y_j=k}z_{ij}^{(t,E)}.
$$

Aqui $n_{ik}$ conta os exemplos da classe após a reserva de validação. Cada $z_{ij}^{(t,E)}$ é a representação produzida no lote de origem, durante a última época $E$. A soma é feita depois do passo do otimizador, mas usa o vetor já calculado **antes daquele passo**. O cliente destaca o tensor do grafo de gradientes. Uma classe ausente fica fora dos dicionários.

Exemplo com dois atributos para facilitar a leitura. Se três setes geram $(1,2)$, $(3,1)$ e $(2,3)$, a soma é $(6,6)$, a contagem é 3 e o protótipo enviado é $(2,2)$. O cálculo soma exemplos, de modo que um lote final menor contribui proporcionalmente ao seu tamanho.

### Por que há outra passagem pelos dados

| Momento | Estado da rede | Produto usado |
|---|---|---|
| Última época | Modo de treino, pesos mudando entre lotes | Médias que o servidor recebe para construir o banco |
| Após o último passo | Modo de avaliação, pesos finais fixos | Indicadores de diversidade, incerteza, divergência e concentração |
| Validação | Submodelo treinado sobre dados reservados | Acurácia usada na recompensa |

[`extract`](../../system/flcore/heterogeneity/semantic.py#L47) também calcula médias na segunda passagem para medir a divergência. Na sequência, [`exchange` substitui as médias e contagens do payload](../../system/flcore/clients/clientheraprototype.py#L210) pelas acumuladas na última época. Por isso, recalcular médias com os pesos finais pode produzir vetores diferentes dos que entraram no banco. Também pode produzir outra estimativa de divergência se forem usados os vetores enviados no lugar das médias finais.

## 3. O que atravessa a comunicação

[`request`](../../system/flcore/servers/serverheraprototype.py#L150) envia ao participante os pesos globais completos, a retenção escolhida, a cópia do banco, as opções de perda e as sementes. A poda ocorre no cliente. A resposta contém três objetos principais.

| Objeto | Conteúdo | Consumidor |
|---|---|---|
| `state` | Pesos e vieses do submodelo treinado | Agregação por coordenadas |
| `payload` | ID, rodada, retenção, dimensão, médias por classe, contagens, indicadores, máscaras de validade, cobertura, rodada da referência e versão | Banco de protótipos e histórico semântico |
| `telemetry` | Acertos e tamanho da validação, tempos, recursos e diagnósticos de perda | Aceitação, recompensa e relatórios |

[`encode` e `decode`](../../system/flcore/heterogeneity/prototype_protocol.py#L19) serializam tensores em float32 com base64. Um vetor de 512 posições ocupa 2.048 bytes crus e 2.732 caracteres base64 antes dos campos JSON. Um cliente com quatro classes envia quatro vetores, além de contagens, metadados e parâmetros. No retorno aos clientes, o banco relacional pode ser maior porque preserva uma linha por contribuição de classe e também a soma de cada classe.

[`read_payload`](../../system/flcore/heterogeneity/prototype_protocol.py#L55) verifica identidade, rodada, dimensão, classes, contagens e validade numérica. Uma resposta rejeitada por atraso ou descarte ainda consome recursos. Seus protótipos ficam fora do banco e do histórico semântico aceito.

## 4. O que o servidor produz

[`build_reference`](../../system/flcore/heterogeneity/prototype_protocol.py#L86) recebe os envios aceitos na ordem de processamento. No modo relacional, cada classe $k$ com $m_k$ contribuições produz os seguintes objetos.

| Campo do banco | Forma | Significado |
|---|---|---|
| `contributors[k]` | Lista com $m_k$ IDs | Ordem dos clientes que enviaram a classe |
| `relations[k]` | Matriz $R_k$ de $m_k\times d$ | Cada linha contém um protótipo local multiplicado por um peso |
| `prototypes[k]` | Vetor $g_k$ de dimensão $d$ | Soma das linhas de $R_k$, chamada de protótipo consistente |
| `round` e `dimension` | Dois inteiros comuns ao banco | Rodada de construção e largura da representação |

O nome `prototypes` aparece em dois lugares. Na resposta do cliente, significa **média local**. Na referência relacional distribuída pelo servidor, significa **soma das contribuições ponderadas**.

### Como os pesos são definidos

Sejam $n_i=\sum_k n_{ik}$ e $C$ o número total de classes. O servidor mede quanto a distribuição local se afasta da uniforme, incluindo classes ausentes com frequência zero. Depois combina participação no total de amostras e participação na discrepância total.

$$
\delta_i=\sqrt{\frac12\sum_{k=1}^{C}\left(\frac{n_{ik}}{n_i}-\frac1C\right)^2},
\qquad
u_i=\sigma\left(\frac{n_i}{\sum_l n_l}-\frac{\delta_i}{\sum_l\delta_l}\right),
\qquad
\omega_i=\frac{u_i}{\sum_l u_l}.
$$

A função $\sigma$ é a sigmoide. Mantidos os demais termos, uma participação maior em amostras aumenta o argumento e uma discrepância relativa maior o reduz. Os pesos são calculados uma vez para a lista inteira de aceitos. A recompensa do LinUCB não entra nessa equação.

**A posição importa quando faltam classes.** Se os aceitos são A, B e C, mas só B e C enviaram o 7, a lista dessa classe contém os vetores de B e C. O código usa os dois primeiros pesos globais, de A e B, nessa ordem. Portanto,

$$
R_7=\begin{bmatrix}\omega_A v_{B7}\\\omega_B v_{C7}\end{bmatrix},
\qquad g_7=\omega_A v_{B7}+\omega_B v_{C7}.
$$

A soma dos pesos usados pode ser menor que 1. O código mantém a associação por posição sem renormalizar por classe. Isso altera a escala do alvo de CPDR e pode mudar a direção da combinação. A [auditoria](revisao.md) registra um caso observado no MNIST. O parâmetro `--hera-semantic-neighbors` não altera essa operação.

## 5. Como o banco modifica o treino seguinte

[`semantic_losses`](../../system/flcore/heterogeneity/prototype_protocol.py#L121) trata os vetores recebidos como referências fixas. O gradiente flui pela representação atual do cliente. A atualização do banco seguinte acontece no servidor depois que as respostas chegam.

### CPDR orienta os valores das características

Para uma representação $z$ da classe $k$, CPDR compara cada componente com o alvo $g_k$. A perda é a média dos erros quadráticos sobre lote e dimensões. O cálculo usa os vetores em sua escala original. Alterar a magnitude do alvo pode alterar a perda mesmo quando a direção permanece igual.

### RPCL orienta a direção relativa

O positivo da classe é a média das linhas ponderadas, $p_k^+=g_k/m_k$. Para vetores não nulos de magnitude usual, a normalização L2 faz o positivo apontar na mesma direção de $g_k$. As linhas individuais ainda importam porque entram separadamente como negativas para outras classes.

Para cada rótulo do lote, o código acrescenta à lista de negativos as linhas de todas as outras classes. Depois **todos os exemplos usam a lista compartilhada**, mantendo repetições. Com rótulos 7 e 1 no lote, as linhas de 7 entram por causa do exemplo de 1. Assim, também aparecem entre os negativos usados pelo próprio exemplo de 7. O código compara os cossenos após divisão pela temperatura, 0,05 por padrão, e aplica entropia cruzada com o positivo na primeira posição.

### Como os termos se combinam

No padrão relacional, $L=L_{CE}+\lambda_{CPDR}L_{CPDR}+\lambda_{RPCL}L_{RPCL}$, com ambos os pesos iguais a 1. A CE continua usando os logits e os rótulos verdadeiros. Durante a primeira rodada o banco está vazio, os dois termos extras valem zero e os clientes produzem as primeiras referências.

## 6. Exemplo numérico de ponta a ponta

Este exemplo didático usa duas classes e dois atributos. Os valores foram conferidos em CPU com `build_reference`, serialização e `semantic_losses` do repositório.

| Cliente | Contagens das classes 0 e 1 | Média da classe 0 | Média da classe 1 |
|---|---|---|---|
| A | 3 e 1 | $(2,0)$ | $(0,2)$ |
| B | 1 e 3 | $(0,2)$ | $(0,2)$ |

Os clientes têm o mesmo tamanho e a mesma discrepância, $\delta_A=\delta_B=0{,}25$. Cada peso vale 0,5. Para a classe 0, as linhas ponderadas são $(1,0)$ e $(0,1)$. O servidor envia o alvo $(1,1)$ e as duas linhas. Para a classe 1, as linhas são $(0,1)$ e $(0,1)$.

Na rodada seguinte, considere um lote com um único exemplo da classe 0 cuja representação é $(2,1)$.

| Operação | Resultado |
|---|---|
| CPDR | $((2-1)^2+(1-1)^2)/2=0{,}5$ |
| Positivo RPCL | Média das duas linhas da classe 0, $(0{,}5,0{,}5)$ |
| Negativos RPCL | Duas cópias de $(0,1)$ vindas da classe 1 |
| Similaridades antes da temperatura | Aproximadamente 0,94868 para o positivo e 0,44721 para cada negativo |
| RPCL com temperatura 0,05 | Aproximadamente 0,00008821 |
| Perda total com pesos padrão | CE mais aproximadamente 0,50008821 |

O exemplo mostra por que as perdas podem ter escalas diferentes. A direção já distingue bem o positivo dos negativos, mas ainda há erro na primeira coordenada do alvo bruto.

Em `simple`, a mesma classe 0 recebe a média por suporte $(3(2,0)+1(0,2))/4=(1{,}5,0{,}5)$. O alinhamento MSE vale 0,25 e o termo contrastivo é zero. Mudar o tipo de banco altera tanto o alvo quanto a perda disponível.

## 7. Como os protótipos influenciam o LinUCB

O LinUCB recebe um resumo numérico do histórico de cada cliente. Os vetores de 512 posições permanecem no mecanismo de colaboração. [`extract` e `history_context`](../../system/flcore/heterogeneity/semantic.py) fazem a ligação entre os dois.

| Indicador | Origem | Dependência do banco recebido |
|---|---|---|
| H | Entropia da distribuição de rótulos locais | Pode ser calculado sem referência |
| U | Entropia média das previsões da rede final | Pode ser calculado sem referência |
| D | Distância de cosseno entre a média local final e o alvo global da mesma classe, dividida por dois e ponderada por suporte | Exige classes compartilhadas e vetores com norma suficiente |
| Q | Concentração das características em torno das médias locais, relativa à energia total dos vetores | Usa estatísticas locais |

A cobertura indica a fração dos exemplos com comparação válida para D. Ausência de comparação gera valor zero e máscara inválida. Isso permite distinguir falta de informação de concordância perfeita. A política também recebe idade, retenção anterior e disponibilidade do histórico.

O banco pode influenciar a escolha de largura diretamente por D e indiretamente pelas mudanças no modelo, nos tempos e nos bytes transmitidos. A recompensa padrão combina acurácia de validação, energia e tempo. Não existe uma regra fixa que obrigue um cliente com D alto a receber um modelo maior.

Na [execução curta](experimentos.md), todos os participantes da segunda rodada treinaram com o banco da primeira. Apenas o cliente 22 tinha histórico próprio aceito. Ele já podia usar H, U e Q para escolher a retenção, embora D da primeira rodada fosse inválido por falta de referência inicial.

## 8. Quando as referências ficam indisponíveis

| Situação | Comportamento da implementação |
|---|---|
| Aquecimento ou banco vencido | [`snapshot`](../../system/flcore/servers/serverheraprototype.py#L127) entrega uma referência vazia. Os padrões são uma rodada de aquecimento e idade máxima de cinco rodadas. |
| Nenhuma resposta aceita | Preserva o banco com a data original. A idade continua aumentando. |
| Houve aceites, mas ninguém enviou uma classe antiga | O novo banco substitui o anterior e perde essa classe. |
| Rótulo do lote ausente no banco | Usa a própria característica destacada como alvo e positivo. A contribuição MSE é zero. Ainda pode haver gradiente contrastivo pelos negativos. |
| Todas as distribuições aceitas são exatamente uniformes | A discrepância total é zero. A construção relacional lança erro explícito. |
| Há relações e RPCL ativo, mas o lote não produz negativos | A perda lança erro explícito. Banco totalmente vazio segue o caminho seguro de perda semântica zero. |
| Resposta válida rejeitada | Atualiza o registro de recursos. Os últimos indicadores aceitos daquele cliente continuam sujeitos à expiração. |

## 9. Como investigar os protótipos em um experimento

Comece pelo `config.json` da execução para identificar `prototype_kind`, `prototype_options` e `local_only`. No arquivo `*_policy.json`, selecione uma rodada e acompanhe os campos abaixo.

| Pergunta | Onde verificar |
|---|---|
| Qual banco foi produzido ou preservado ao final da rodada? | `semantic_bank_round` |
| Qual referência o cliente realmente recebeu? | `clients[].semantic_payload.reference_round` |
| Quais classes o cliente enviou e com quantos exemplos? | `clients[].semantic_payload.counts` e `clients[].status` para confirmar aceite |
| O cliente conseguiu comparar suas classes com o banco? | `semantic_payload.coverage`, `indicators.D` e `valid.D` dentro do registro do cliente |
| Quanto cada termo contribuiu para a perda? | `clients[].loss_diagnostics[]` com `ce`, `cpdr`, `rpcl`, `weighted_cpdr`, `weighted_rpcl` e `total` |
| O histórico semântico orientou a retenção? | `clients[].selection_context` e `clients[].alpha_info.fallback`, considerando a política configurada |
| Qual foi o volume semântico da troca? | `clients[].round_stats.semantic_upload_bytes` e `semantic_download_bytes` |

**Para estudar os vetores, preserve checkpoints.** [`Payload.metadata`](../../system/flcore/heterogeneity/semantic.py#L35) exclui os protótipos do JSON. O arquivo `global_model.pt` contém apenas os pesos e `embeddings.npz` contém representações de exemplos de teste. Em uma geração preservada, o [`server.pt`](../../system/flcore/servers/serverheraprototype.py#L388) contém `reference` com o banco e `history` com o último envio aceito de cada cliente. Para acompanhar cada rodada, use `--hera-checkpoint-every 1 --hera-keep-checkpoints` e considere o espaço necessário para todos os estados locais.

## 10. Como isolar cada mecanismo

| Pergunta experimental | Alteração em relação ao padrão | O que continua ativo |
|---|---|---|
| Quanto a perda contrastiva contribui? | `HERA_RPCL_WEIGHT=0` | CPDR, construção relacional, indicadores e política |
| Quanto o alinhamento bruto contribui? | `HERA_CPDR_WEIGHT=0` | RPCL e banco relacional |
| E se as referências não alterarem diretamente os gradientes? | `HERA_RPCL_WEIGHT=0 HERA_CPDR_WEIGHT=0` | Extração, comunicação, construção do banco e política semântica |
| E se a política escolher larguras só pelos recursos? | `HERA_PROTOTYPE_POLICY=resources` | Banco e perdas semânticas |
| Como se comporta a média por classe? | `HERA_PROTOTYPE_KIND=simple` | MSE com `HERA_ALIGN_WEIGHT` e agregação global de pesos |

Use `ALGORITHMS=HERAFL` para executar apenas esse método. Mantenha a mesma partição e registre as retenções de cada ensaio. Mesmo com sementes iguais, a política pode mudar as larguras em resposta aos tempos e às métricas. Para comparar perdas com uma largura única, `PRUNING_ARMS=1.0` fixa a rede completa. Essa escolha também remove a variação de poda e deve ser identificada no relatório.
