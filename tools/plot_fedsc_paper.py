"""Plot measured FedSC, FedAvg and FedLOAD results using the paper's figure layouts."""

import argparse
import re
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from comparison_metrics import style


METHODS = (
    ('FedSC', 'FedSC', ''),
    ('FedAvg', 'FedSC', '-fedavg'),
    ('FedLOAD', 'FedLoad', '-fedload'),
)


def find_result(root, dataset, goal, algorithm='FedSC'):
    prefix = f'{dataset}_{algorithm}_{goal}_0.h5'
    return max((p for p in root.rglob('*.h5') if p.name == prefix),
               key=lambda path: path.stat().st_mtime_ns, default=None)


def find_comparison(root, dataset, goal):
    return {method: find_result(root, dataset, goal + suffix, algorithm)
            for method, algorithm, suffix in METHODS}


def series(path):
    with h5py.File(path, 'r') as file:
        return file['eval_rounds'][:], 100 * file['rs_test_acc'][:]


def save(fig, output, name):
    path = output / f'{name}.png'
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(path)


def comparison_plots(pair, output):
    metrics = (
        ('rs_test_acc', 100, 'Acurácia de teste (%)', 'comparacao_acuracia'),
        ('rs_train_loss', 1, 'Perda de treino', 'comparacao_perda'),
        ('rs_test_auc', 1, 'AUC de teste', 'comparacao_auc'),
    )
    for metric, scale, label, name in metrics:
        fig, ax = plt.subplots(figsize=(6, 4), layout='constrained')
        for method, path in pair.items():
            with h5py.File(path, 'r') as file:
                ax.plot(file['eval_rounds'][:], scale * file[metric][:], label=method, color=style(method)[1])
        ax.set(xlabel='Rodada', ylabel=label)
        ax.grid(alpha=.25)
        ax.legend()
        save(fig, output, name)

def embedding_plot(panels, output, name, columns, *, comparison_style=False):
    rows = (len(panels) + columns - 1) // columns
    if comparison_style:
        from comparison_metrics import save as save_comparison
    fig, axes = plt.subplots(
        rows, columns, squeeze=False,
        figsize=(12, 6.5 * rows) if comparison_style else (4 * columns, 3.3 * rows),
        layout=None if comparison_style else 'constrained',
    )
    shown = False
    for ax, (title, path) in zip(axes.flat, panels):
        embeddings = path.parent / 'embeddings.npz'
        if not embeddings.exists():
            ax.set_axis_off()
            continue
        with np.load(embeddings) as data:
            features, labels = data['features'], data['labels']
        if len(features) < 3:
            ax.set_axis_off()
            continue
        if not np.isfinite(features).all():
            reason = 'Embeddings com valores não finitos'
        elif np.all(features == features[0]):
            reason = 'Embeddings idênticos'
        else:
            reason = None
        if reason:
            print(f'{name}: {title}: {reason}.')
            ax.set_title(title)
            ax.text(.5, .5, reason, ha='center', va='center', transform=ax.transAxes)
            ax.set_axis_off()
            shown = True
            continue
        coordinates = TSNE(n_components=2, random_state=66, perplexity=min(30, (len(features)-1)/2),
                           init='pca', learning_rate='auto').fit_transform(features)
        _, color, marker, _ = style(title.rsplit(' · ', 1)[-1])
        if not comparison_style:
            marker = 'o'
        for label in np.unique(labels):
            selected = labels == label
            ax.scatter(*coordinates[selected].T, s=10 if comparison_style else 3,
                       marker=marker, alpha=.6,
                       color=plt.cm.tab10(int(label) % 10), label=str(label))
        if len(np.unique(labels)) <= 10:
            legend_size = 8 if comparison_style else 6
            ax.legend(title='Classe', fontsize=legend_size, title_fontsize=legend_size, ncol=2, loc='best')
        ax.set_title(f'{title} ({series(path)[1][-1]:.2f}%)',
                     **({'color': color} if color else {}))
        if comparison_style:
            ax.set(xlabel='Componente 1', ylabel='Componente 2')
            ax.set_axisbelow(True)
            ax.grid(alpha=.3)
        else:
            ax.set(xticks=[], yticks=[])
        shown = True
    for ax in list(axes.flat)[len(panels):]:
        ax.set_axis_off()
    if shown:
        if comparison_style:
            fig.suptitle('Projeção t-SNE dos embeddings de teste')
            fig.tight_layout()
            save_comparison(fig, output, name, ('png',))
        else:
            save(fig, output, name)
    else:
        plt.close(fig)
        print(f'{name}: requer pelo menos três embeddings por painel.')


def landscape_plot(path, output):
    available = [(r, path.parent / f'landscape-{r}.npz') for r in (1, 2)]
    available = [(r, file) for r, file in available if file.exists()]
    if not available:
        print('Figura 1b: sem paisagens salvas. Ative LANDSCAPE_POINTS e selecione ao menos dois clientes por rodada.')
        return
    fig = plt.figure(figsize=(11, 3.5 * len(available)), layout='constrained')
    for row, (round_index, file) in enumerate(available):
        with np.load(file) as data:
            grid, losses, ids, markers = (data[k] for k in ('grid', 'losses', 'client_ids', 'markers'))
        for col, (label, values) in enumerate(zip([f'Cliente {i}' for i in ids] + ['Global'], losses)):
            ax = fig.add_subplot(len(available), 3, 3 * row + col + 1, projection='3d' if col == 2 else None)
            if col == 2:
                surface = ax.plot_surface(*np.meshgrid(grid, grid), values, cmap='viridis')
                ax.set_zlabel('Entropia cruzada')
                fig.colorbar(surface, ax=ax, shrink=.65)
            else:
                ax.contour(grid, grid, values, levels=12, cmap='viridis')
                ax.scatter(*markers[col], marker='s', label='Modelo local')
                ax.scatter(0, 0, marker='D', label='Modelo global')
                ax.legend(fontsize=7)
            ax.set_title(f'Rodada {round_index} · {label}')
    save(fig, output, 'figura_1b_paisagem_de_perda')


def ablations(root, dataset, goal, pair, output, client_cases):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout='constrained')
    for ax, key, label, values in zip(axes, ('tau', 'neighbors'), ('Temperatura τ', 'Vizinhos M'),
                                      (('.02', '.04', '.05', '.06', '.07', '.08', '.09', '.10', '.11', '.13'),
                                       ('0', '1', '2', '4', '6'))):
        runs = [(float(v), find_result(root, dataset, f'{goal}-{key}-{v}')) for v in values]
        runs = [(v, p) for v, p in runs if p]
        if runs:
            ax.plot([v for v, _ in runs], [series(p)[1][-1] for _, p in runs], 'o-', label='FedSC',
                    color=style('FedSC')[1])
            for method, color in (('FedAvg', 'tab:orange'), ('FedLOAD', 'tab:green')):
                if method in pair:
                    ax.axhline(series(pair[method])[1][-1], linestyle='--', color=color, label=method)
            ax.legend()
        ax.set(xlabel=label, ylabel='Acurácia final (%)')
    if any(ax.has_data() for ax in axes):
        save(fig, output, 'figura_5_temperatura_e_vizinhos')
    else:
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout='constrained')
    cases = [(count, source, f'{goal}-clients-{count}') for count, source in client_cases]
    for ax, label, runs in zip(axes, ('Clientes K', 'Épocas locais E'),
                               (cases, [(e, dataset, f'{goal}-epochs-{e}') for e in (5, 10, 20)])):
        positions = {int(x): i for i, (x, _, _) in enumerate(runs)}
        ax.set_xticks(list(positions.values()), list(positions))
        bar_width = .7 / len(pair)
        for i, (method, algorithm, suffix) in enumerate(spec for spec in METHODS if spec[0] in pair):
            points = [(int(x), find_result(root, source, run + suffix, algorithm))
                      for x, source, run in runs]
            points = [(x, p) for x, p in points if p]
            if points:
                ax.bar([positions[x] + (i - (len(pair) - 1) / 2) * bar_width for x, _ in points],
                       [series(p)[1][-1] for _, p in points], width=bar_width, label=method,
                       color=style(method)[1])
        if ax.has_data():
            ax.legend()
        ax.set(xlabel=label, ylabel='Acurácia final (%)')
    if any(ax.has_data() for ax in axes):
        save(fig, output, 'figura_6_clientes_e_epocas')
    else:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--goal')
    parser.add_argument('--client-case', action='append', default=[], metavar='K=DATASET')
    parser.add_argument('--scenario-case', action='append', default=[], metavar='LABEL=DATASET')
    args = parser.parse_args()
    root, dataset = args.results_dir, args.dataset
    goal = args.goal
    if not goal:
        prefix = f'{dataset}_FedSC_'
        paths = [p for p in root.rglob('*.h5') if p.name.startswith(prefix) and p.name.endswith('-fedavg_0.h5')]
        complete = []
        for path in paths:
            candidate = path.name.removeprefix(prefix).removesuffix('-fedavg_0.h5')
            if re.search(r'-(?:(?:epochs|clients)-\d+|scenario-.+)$', candidate):
                continue
            if find_result(root, dataset, candidate):
                fedload = find_result(root, dataset, candidate + '-fedload', 'FedLoad')
                complete.append((fedload is not None, path.stat().st_mtime_ns, candidate))
        if not complete:
            parser.error(f'Nenhum par FedSC/FedAvg encontrado para {dataset}.')
        goal = max(complete)[2]
    pair = find_comparison(root, dataset, goal)
    if not pair['FedSC'] or not pair['FedAvg']:
        parser.error(f'Faltam resultados do par FedSC/FedAvg para {dataset}, GOAL={goal}.')
    if not pair['FedLOAD']:
        del pair['FedLOAD']
        print(f'Histórico FedLOAD ausente para {dataset}, GOAL={goal}.')
    for method, path in pair.items():
        rounds, accuracy = series(path)
        print(f'{method} | acurácia na rodada {rounds[-1]} = {accuracy[-1]:.2f}%')
    name = re.sub(r'[^a-zA-Z0-9_.-]', '_', f'{dataset}_{goal}_paper')
    output = root / 'comparison' / name
    output.mkdir(parents=True, exist_ok=True)
    comparison_plots(pair, output)
    embedding_plot([(method, pair[method]) for method in ('FedSC', 'FedAvg')], output,
                   'figura_1c_tsne_fedsc_fedavg', 2)
    if 'FedLOAD' in pair:
        embedding_plot(list(pair.items()), output, 'comparacao_tsne', 3)
    landscape_plot(pair['FedAvg'], output)
    ablations(root, dataset, goal, pair, output, [entry.split('=', 1) for entry in args.client_case])
    panels = []
    for label, source in (entry.split('=', 1) for entry in args.scenario_case):
        runs = find_comparison(root, source, f'{goal}-scenario-{label}')
        for method, path in runs.items():
            if path:
                panels.append((f'{label} · {method}', path))
        if not any(runs.values()):
            legacy = find_result(root, source, goal + '-scenario')
            if legacy:
                panels.append((label, legacy))
    if panels:
        embedding_plot(panels, output, 'figura_7_tsne_cenarios', 3)


if __name__ == '__main__':
    main()
