#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
plot_only=0
fedload_only=0
fedsc_only=0
case "${1:-}" in
    --plot-only) plot_only=1; shift ;;
    --fedload-only) fedload_only=1; shift ;;
    --fedsc-only) fedsc_only=1; shift ;;
    -h|--help)
        cat <<'USAGE'
Uso: ./run_fedsc.sh [--plot-only | --fedload-only | --fedsc-only [opções de main.py]]

DATASET=Cifar10_NID1_02  Partição padrão (NID1, α=0,2, 10 clientes)
MODEL=ResNet10        Modelo do PFLlib
DEVICE=cuda           Use cpu para executar sem GPU
DEVICE_ID=0           GPU visível ao processo
NUM_ROUNDS=50         Rodadas federadas
LOCAL_EPOCHS=10       Épocas locais
BATCH_SIZE=64         Tamanho do lote
SELECTION_FRACTION=.5 Fração de clientes por rodada
LEARNING_RATE=.01      Taxa de aprendizado
EVAL_GAP=1            Intervalo entre avaliações
POLICY_SEED=66        Semente do treinamento
GOAL                  Identificador do treino ou do resultado a plotar
PYTHON                Interpretador explícito, dispensando a ativação do Conda

PLOT_SAMPLES=2000     Amostras aproximadas para t-SNE
LANDSCAPE_POINTS=11   Resolução da paisagem de perda (0 para desativar)
PAPER_SWEEPS=1        Executa as varreduras de τ, M e épocas locais E
CLIENT_CASES          Partições adicionais, ex. "30=Cifar10_NID1_02_K30 50=Cifar10_NID1_02_K50"
SCENARIO_CASES        Cenários adicionais, ex. "NID1_005=Cifar10_NID1_005 LT10=Cifar10_LT10"

Com --plot-only e sem GOAL, prioriza o trio FedSC/FedAvg/FedLOAD mais recente do dataset.
USAGE
        exit 0 ;;
esac
if (( $# && ! fedsc_only )); then
    echo 'Argumento desconhecido. Consulte ./run_fedsc.sh --help.' >&2
    exit 2
fi

if [[ -z "${PYTHON:-}" ]]; then
    if command -v conda >/dev/null 2>&1; then
        conda_base="$(conda info --base)"
    else
        conda_base="${MINICONDA_DIR:-$HOME/miniconda3}"
    fi
    conda_profile="$conda_base/etc/profile.d/conda.sh"
    if [[ ! -r "$conda_profile" ]]; then
        echo 'Conda não encontrado. Informe MINICONDA_DIR ou defina PYTHON com o interpretador do PFLlib.' >&2
        exit 1
    fi
    # Os scripts de ativação do Conda podem consultar variáveis ainda indefinidas.
    set +u
    source "$conda_profile"
    conda activate pfllib
    set -u
    PYTHON=python
fi

dataset="${DATASET:-Cifar10_NID1_02}"
goal="${GOAL:-}"
root_plot_args=(--results-dir "$root/results" --dataset "$dataset")
selection_fraction="${SELECTION_FRACTION:-.5}"
read -r -a client_cases <<< "${CLIENT_CASES:-}"
read -r -a scenario_cases <<< "${SCENARIO_CASES:-}"
for entry in "${client_cases[@]}"; do root_plot_args+=(--client-case "$entry"); done
for entry in "${scenario_cases[@]}"; do root_plot_args+=(--scenario-case "$entry"); done

run_training() {
    local algorithm="$1" partition="$2" run_goal="$3" config metadata clients classes scenario expected_clients nid1_clients
    shift 3
    expected_clients=""
    if [[ "${1:-}" == --expected-clients ]]; then
        expected_clients="$2"
        shift 2
    fi
    config="$root/dataset/$partition/config.json"
    nid1_clients=""
    case "$partition" in
        Cifar10_NID1_02) nid1_clients=10 ;;
        Cifar10_NID1_02_K30) nid1_clients=30 ;;
    esac
    if [[ ! -e "$root/dataset/$partition" && -n "$nid1_clients" ]]; then
        "$PYTHON" "$root/tools/prepare_fedsc_cifar10.py" \
            --cache "$root/dataset/Cifar10/rawdata" --output "$root/dataset/$partition" \
            --num-clients "$nid1_clients"
    fi
    if [[ ! -f "$config" ]]; then
        printf 'Partição ausente: %s\n' "$config" >&2
        exit 1
    fi
    metadata="$("$PYTHON" - "$config" <<'PY'
import json
import sys
from pathlib import Path

config = json.loads(Path(sys.argv[1]).read_text())
scenario = config.get('scenario')
if scenario is None:
    scenario = 'non-iid' if config.get('non_iid') else 'iid'
print(config['num_clients'], config['num_classes'], scenario.replace('_', '-'))
PY
)"
    read -r clients classes scenario <<< "$metadata"
    if [[ -n "$nid1_clients" ]]; then
        expected_clients="${expected_clients:-$nid1_clients}"
        if [[ "$scenario" != "non-iid" ]]; then
            printf '%s precisa ser uma partição não IID.\n' "$partition" >&2
            exit 1
        fi
    fi
    if [[ -n "$expected_clients" && "$clients" != "$expected_clients" ]]; then
        printf 'A partição %s tem %s clientes. Esperado K=%s.\n' "$partition" "$clients" "$expected_clients" >&2
        exit 1
    fi
    printf 'Experimento | dataset=%s | cenário=%s | goal=%s\n' "$partition" "$scenario" "$run_goal"
    (
        cd "$root/system"
        "$PYTHON" main.py -algo "$algorithm" -data "$partition" -go "$run_goal" \
            -m "${MODEL:-ResNet10}" -dev "${DEVICE:-cuda}" -did "${DEVICE_ID:-0}" \
            -nc "$clients" -ncl "$classes" --scenario "$scenario" \
            -gr "${NUM_ROUNDS:-50}" -ls "${LOCAL_EPOCHS:-10}" -lbs "${BATCH_SIZE:-64}" \
            -jr "$selection_fraction" -lr "${LEARNING_RATE:-.01}" \
            -eg "${EVAL_GAP:-1}" --policy-seed "${POLICY_SEED:-66}" "$@"
    )
}

run_fedload() {
    local partition="$1" run_goal="$2" plot_samples="$3"
    shift 3
    run_training FedLoad "$partition" "$run_goal-fedload" "$@" \
        --fedsc-plot-samples "$plot_samples"
}

run_comparison() {
    local partition="$1" run_goal="$2" plot_samples="$3" landscape_points="$4"
    shift 4
    run_training FedSC "$partition" "$run_goal" "$@" --fedsc-plot-samples "$plot_samples"
    run_training FedSC "$partition" "$run_goal-fedavg" "$@" --fedsc-no-semantics \
        --fedsc-plot-samples "$plot_samples" --fedsc-landscape-points "$landscape_points"
    run_fedload "$partition" "$run_goal" "$plot_samples" "$@"
}

if (( ! plot_only )); then
    goal="${goal:-fedsc-$(date +%Y%m%d-%H%M%S)-$$}"
    if (( fedsc_only )); then
        run_training FedSC "$dataset" "$goal" --fedsc-plot-samples "${PLOT_SAMPLES:-2000}" "$@"
        exit 0
    fi
    if (( fedload_only )); then
        run_fedload "$dataset" "$goal" "${PLOT_SAMPLES:-2000}"
        exit 0
    fi
    run_comparison "$dataset" "$goal" "${PLOT_SAMPLES:-2000}" "${LANDSCAPE_POINTS:-11}"

    if [[ "${PAPER_SWEEPS:-0}" == "1" ]]; then
        for tau in .02 .04 .05 .06 .07 .08 .09 .10 .11 .13; do
            run_training FedSC "$dataset" "$goal-tau-$tau" --fedsc-temperature "$tau"
        done
        for neighbors in 0 1 2 4 6; do
            run_training FedSC "$dataset" "$goal-neighbors-$neighbors" --fedsc-neighbors "$neighbors"
        done
        for epochs in 5 10 20; do
            run_comparison "$dataset" "$goal-epochs-$epochs" 0 0 -ls "$epochs"
        done
    fi
    for entry in "${client_cases[@]}"; do
        count="${entry%%=*}"
        partition="${entry#*=}"
        run_comparison "$partition" "$goal-clients-$count" 0 0 --expected-clients "$count"
    done
    for entry in "${scenario_cases[@]}"; do
        run_comparison "${entry#*=}" "$goal-scenario-${entry%%=*}" "${PLOT_SAMPLES:-2000}" 0
    done
fi

if [[ -n "$goal" ]]; then
    root_plot_args+=(--goal "$goal")
fi
"$PYTHON" "$root/tools/plot_fedsc_paper.py" "${root_plot_args[@]}"
