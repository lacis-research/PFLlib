# Formulação operacional do HeraFL

[Fluxo e pseudocódigos](../herafl_execution_flow.md) · [Parâmetros](parametros.md) · [Protótipos](prototipos.md)

## Problema e seleção

Há $K$ clientes com treino útil $D_i$ de tamanho $n_i$, validação $V_i$ e teste $D_i^{teste}$, $C$ classes e dimensão de representação $d$. O servidor mantém pesos $W_{t-1}$ e um banco datado ao iniciar $t$. O objetivo supervisionado de referência seria a CE empírica ponderada por amostra. O código otimiza perdas locais em recortes distintos e aprende uma política por recompensa. Não calcula o gradiente de uma função global única para essas duas tarefas.

[`FedLoad.select_clients`](../../system/flcore/servers/serverfedload.py) toma $m=\max(1,\lfloor K\rho\rfloor)$ clientes sem reposição, formando a sequência $S_t$. Se a fração for aleatória, sorteia antes um inteiro entre $m$ e $K$ inclusive. Denote por $A_t$ a subsequência aceita, preservando a ordem. Com prazo ativo, entram apenas clientes viáveis, ativos e com tempo menor ou igual ao mínimo entre prazo e limite adicional habilitado.

## Estado observado e escolha de largura

[`get_context`](../../system/flcore/clients/clientfedload.py) e [`vectorize_context`](../../system/flcore/heterogeneity/linucb_fedload.py) limitam a $[0,1]$ o vetor

$$
x_i^0=(e_{cmp},e_{up},e_{down},f_i,n_i/n_{\max},c_i,\bar b_i).
$$

Os três primeiros são atributos normalizados. Frequência e ciclos iniciais usam os intervalos do perfil. Com medição, $c_i$ passa a ser tempo de computação dividido por $n_i$ e pela escala de 0,002 s por amostra. A banda média usa as últimas dez observações no perfil `paper`, cada uma normalizada por $(b-1)/74$, com $b$ em Mbps. [`profiles`](../../system/flcore/heterogeneity/profiles.py) usa máximos de 75, 25 ou 5 Mbps. `sample_system_state` sorteia banda entre 1 e o máximo, frequência entre 85% e 105% da nominal e ciclos entre 85% e 115% da base, respeitando os intervalos do perfil. O contexto da escolha antecede esse sorteio.

[`extract`](../../system/flcore/heterogeneity/semantic.py) usa as representações finais $z_j$, probabilidades softmax $p_j$, proporções $q_k=n_{ik}/n_i$ e médias finais $\mu_k$ de cada classe presente. Seja $J$ o conjunto de classes com referência $g_k$ e ambas as normas acima de $10^{-12}$. Com $N_J=\sum_{k\in J}n_{ik}$ e $M=\sum_j\|z_j\|^2$,

$$
H=-\frac{\sum_{q_k>0}q_k\log q_k}{\log C},\qquad
U=-\frac{\sum_{j,k}p_{jk}\log\max(p_{jk},10^{-30})}{n_i\log C},
$$

$$
D=\frac{\sum_{k\in J}n_{ik}(1-\cos(\mu_k,g_k))}{2N_J},\qquad
Q=1-\frac{\sum_k\max(0,\sum_{j:y_j=k}\|z_j\|^2-n_{ik}\|\mu_k\|^2)}{M}.
$$

H mede diversidade, U incerteza preditiva, D divergência e Q concentração em torno das médias. U aqui é um indicador para decisões futuras. Para uma classe usa-se divisor 1 no lugar de $\log C$. D é inválido sem cobertura e Q com $M\le10^{-12}$. O código limita D e Q ao intervalo unitário e usa zero nos casos inválidos.

`history_context` e `SemanticLinUCB.enable` concatenam a $x_i^0$ os quatro indicadores, quatro máscaras de validade, idade relativa saturada, retenção anterior, cobertura $N_J/n_i$ e disponibilidade de algum indicador. São 19 entradas. A idade do último envio aceito deve estar entre 1 e o limite $L$. D exige ainda referência com idade até $L$. Campos desativados ou inválidos recebem zero, inclusive a cobertura quando D é inválido. A idade usa divisor $\max(L,1)$ e vale 1 sem histórico. A retenção pode persistir mesmo com histórico expirado.

### Viabilidade e LinUCB

[`choose_retention`](../../system/flcore/servers/serverheraprototype.py) pré-calcula bytes ativos $B_a$ e fração $f_a=B_a/B_1$ em relação à rede completa. Estima memória por $3B_a$ para SGD ou $5B_a$ para Adam. Com $E$ épocas e última observação $(c,f)$ em segundos e fração de parâmetros,

$$
\widehat c_a=
\begin{cases}
c f_a/\max(f,10^{-12}) & \text{com observação},\\
0{,}002\,n_{\max}(E+1) f_a & \text{sem observação}.
\end{cases}
$$

Ao custo em segundos soma-se $8\widehat B/(10^6 b)$. A estimativa de bytes inclui pedido sem pesos, tamanho codificado do estado global menos quatro bytes de `null`, $4B_a/3$ e $C(16d/3+128)+4096$ para o restante do envio. Os dois limites são opcionais e inclusivos. Sem braço viável não há treino nem substituição.

[`compute_alpha_r_i` e `update`](../../system/flcore/heterogeneity/linucb_fedload.py) e [`choose_semantic`](../../system/flcore/heterogeneity/semantic.py) usam uma matriz $M_a=I$ e vetor $b_a=0$ iniciais por braço e por política. Para a lista de retenções já atribuídas na rodada concatenada com a candidata $a$, seja $\bar a$ sua média.

$$
\alpha_a=\alpha\,\mathbf1[\bar a\ge\beta],\quad
\theta_a=M_a^{-1}b_a,\quad
s_a=x^\top\theta_a+\alpha_a\sqrt{x^\top M_a^{-1}x}.
$$

Em `proportional` o multiplicador é $\min(1,\bar a/\beta)$, ou 1 com $\beta=0$. A média inclui clientes posteriormente rejeitados. O servidor escolhe a maior pontuação viável. No modo semântico, empate exato favorece o menor braço. A política básica sorteia entre candidatos empatados segundo `np.isclose` após a comparação estrita de melhoria.

```text
Escolher(contexto, pendentes, custos):
    se resources: executar política básica apenas sobre viáveis ou devolver vazio
    obter escolha básica sobre todos os braços, inclusive durante uso semântico
    se nenhum viável: devolver vazio
    se aquecimento, histórico indisponível ou legacy:
        se escolha básica viável: devolvê-la
        senão: maximizar escore básico nos viáveis
    senão: maximizar escore semântico ou heurístico nos viáveis
```

Na heurística, mantenha a parte de exploração do vetor completo e o produto das sete primeiras componentes com seus coeficientes. Substitua o termo linear semântico por

$$
-0{,}6|a-a^*|-0{,}1 f_a,\qquad
a^*=\operatorname{clip}_{[\min a,\max a]}
\left(\operatorname{mean}(\mathcal A)+0{,}6[UQ+D(1-H)-0{,}5]\right),
$$

onde $\mathcal A$ contém todos os braços configurados. No protocolo v3 os coeficientes vêm dos padrões de `enable`.

## Poda e otimização

[`prune_model`](../../system/flcore/heterogeneity/pruning.py) ordena as saídas de cada camada elegível por $\sum_u|W_{\ell,j,u}|$ decrescente sobre os pesos originais. Conserva $\max(1,\lfloor a\,h_\ell\rfloor)$ das $h_\ell$ saídas, com ordenação estável, depois restaura a ordem dos índices. Recorta vieses e propaga índices às entradas seguintes. Ao achatar convoluções, inclui todas as posições espaciais de cada canal. Preserva as saídas das duas últimas camadas Conv/Linear. Na DNN seleciona também entradas pela norma L1 das colunas. Seja $P_a$ esse recorte com mapa de coordenadas.

[`exchange`](../../system/flcore/clients/clientheraprototype.py) inicia $w_0=P_a(W_{t-1})$. Para lote de tamanho $B$, logits $l_j$ e representações $z_j$, [`semantic_losses`](../../system/flcore/heterogeneity/prototype_protocol.py) usa alvo $g_{y_j}$ e positivo $p_j^+$ igual à média das linhas de $R_{y_j}$, a lista ponderada da classe. Classe ausente usa o próprio $z_j$ destacado em ambos. Forme o multiconjunto compartilhado $\mathcal N=\biguplus_{j=1}^B\biguplus_{k\ne y_j}R_k$. Assim uma classe positiva de uma amostra pode contribuir negativos para a mesma amostra por meio de outra. Escreva $s(z,v)=\operatorname{normalize}(z)^\top\operatorname{normalize}(v)/\tau$.

$$
L_{CE}=-B^{-1}\sum_j\log\operatorname{softmax}(l_j)_{y_j},\qquad
L_{CPDR}=(Bd)^{-1}\sum_j\|z_j-g_{y_j}\|^2,
$$

$$
L_{RPCL}=-B^{-1}\sum_j\log
\frac{\exp s(z_j,p_j^+)}
{\exp s(z_j,p_j^+)+\sum_{v\in\mathcal N}\exp s(z_j,v)}.
$$

O código aplica `cross_entropy` aos logits com alvo zero. Banco vazio zera ambos os termos. Com relações, RPCL ativo e nenhum negativo ocorre erro. Em `simple` só há MSE. Alvos fixos não recebem gradiente. A cópia destacada zera a parcela MSE da amostra ausente, mas ainda pode haver gradiente contrastivo pela consulta.

$$
L=L_{CE}+(\lambda_{align}+\lambda_{CPDR})L_{CPDR}+\lambda_{RPCL}L_{RPCL},
\qquad w_{u+1}=w_u-\eta\nabla_{w_u}L.
$$

A atualização acima vale para a CNN padrão, SGD sem momento. [`set_submodel`](../../system/flcore/clients/clientfedload.py) usa Adam com $\epsilon=10^{-7}$ para VGG. Com decaimento ativo a taxa inicial da participação é $\eta\gamma^r$ para $r$ treinos anteriores do cliente, inclusive rejeitados. O download global limpa momentos.

## Custos, recompensa e aprendizado

[`resource_stats`](../../system/flcore/heterogeneity/prototype_protocol.py) soma adaptação, treino, extração e validação em $c$. Para bytes reais codificados em cada direção, $t_\downarrow=8B_\downarrow/(10^6 b)$ e analogamente para subida. Tempo e energia estimados são

$$
T_i=c+t_\downarrow+t_\uparrow,\qquad
E_i=P_{cmp}c+P_\downarrow t_\downarrow+P_\uparrow t_\uparrow.
$$

Os perfis fornecem potências em watts e há fallback para atributos normalizados. [`calculate_reward`](../../system/flcore/servers/serverfedload.py) usa média temporal dos aceitos atuais e média energética histórica dos aceitos do braço, ou a energia do próprio cliente na estreia. Para referência positiva e observação não negativa,

$$
u(v,r)=\max(0,1-|v-r|/r),\qquad
r_i=0{,}6\,\mathrm{Acc}(V_i)+0{,}1u(E_i,\bar E_a)+0{,}3u(T_i,\bar T_t).
$$

Fora desse domínio a utilidade vale 1. Cada aceite atualiza a regressão do braço escolhido com o vetor da decisão, em ambas as dimensões quando a política é semântica,

$$
M_a\gets M_a+xx^\top,\qquad b_a\gets b_a+r_i x.
$$

O histórico de energia só recebe a rodada após todas as recompensas. Estar abaixo da média também pode reduzir a recompensa.

## Duas agregações distintas

[`aggregate_submodels`](../../system/flcore/heterogeneity/pruning.py) opera camada por camada em CPU. Para coordenada global $j$, seja $I_j$ o conjunto de aceitos com massa positiva cujo mapa contém $j$, e $w_{ij}$ seu valor local correspondente.

$$
W_{t,j}=\begin{cases}
\sum_{i\in I_j}n_iw_{ij}/\sum_{i\in I_j}n_i & I_j\ne\varnothing,\\
W_{t-1,j} & I_j=\varnothing.
\end{cases}
$$

[`exchange`](../../system/flcore/clients/clientheraprototype.py) envia $v_{ik}=\sum_{j:y_j=k}z_j^{(E)}/n_{ik}$ usando o forward anterior ao passo de cada lote da última época. [`build_reference`](../../system/flcore/heterogeneity/prototype_protocol.py) usa em `simple` a média de $v_{ik}$ ponderada por $n_{ik}$ entre contribuintes. No modo relacional, indexe aceitos por posição $i=1,\dots,|A_t|$.

$$
\delta_i=\sqrt{\tfrac12\sum_{k=1}^C(n_{ik}/n_i-1/C)^2},\quad
h_i=\sigma\left(\frac{n_i}{\sum_l n_l}-\frac{\delta_i}{\sum_l\delta_l}\right),\quad
\omega_i=h_i/\sum_l h_l.
$$

```text
Banco(aceitos, anterior):
    se vazio: devolver cópia do anterior sem alterar a data
    se simple: devolver médias por classe e listas de contribuintes
    rejeitar clientes sem amostras ou soma de discrepâncias nula
    calcular pesos globais na ordem de aceite
    para cada classe presente:
        listar apenas os vetores disponíveis na ordem de aceite
        multiplicar o j-ésimo vetor pelo j-ésimo peso global
        guardar essas linhas como relações e a soma como protótipo
    devolver novo banco datado, sem completar classes com o banco anterior
```

Se $i_j(k)$ é o contribuinte na posição $j$ da lista compactada, $R_{k,j}=\omega_jv_{i_j(k),k}$ e $g_k=\sum_jR_{k,j}$. Se apenas o segundo cliente contém a classe, seu vetor recebe $\omega_1$. Não há renormalização por classe. Essa distinção afeta tanto o alvo bruto quanto as relações.

## Complexidade por rodada

Considere $m$ participantes viáveis, $P$ parâmetros globais, $P_i$ ativos, $F_i$ custo por exemplo da rede podada, $h$ braços, $p\le19$ entradas e $R$ linhas de relações recebidas. O custo de seleção é $O(mhp^3)$ para inversões explícitas, além da codificação repetida das referências. Cada poda lê os pesos e ordena canais, $O(P+\sum_\ell h_\ell\log h_\ell)$, repetida para reconstruir cada aceite. Agregar custa $O(P+\sum_iP_i)$.

O treino da rede custa $O(E\sum_i n_iF_i)$ mais extração e validação. Para $N$ negativos por lote, RPCL requer $O(BNd)$ operações e memória adicional $O(Nd+BN)$, com $N\le BR$. O custo pode crescer quadraticamente com B. Avaliar inclui todos os testes e treinos úteis na rede completa e uma passagem adicional de teste detalhada.

Em float32, ignorando metadados, cada troca custa aproximadamente $\frac{16}{3}(P+P_i+d(R+C_{ref}+C_i))$ bytes após base64, onde $C_{ref}$ e $C_i$ contam classes disponíveis e locais. Somam-se inicialização e cada avaliação global de ordem $KP$, além de telemetria. A RAM pode reter $K$ mestres, últimos submodelos, momentos, relatórios e as respostas aceitas. Disco reduz residência dos clientes, sem eliminar os buffers da rodada.
