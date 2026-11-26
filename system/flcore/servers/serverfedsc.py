"""FedSC with full-model broadcasts and round-local semantic references."""

import time
import warnings

import torch
from torch import nn

from flcore.clients.clientfedsc import clientFedSC
from flcore.heterogeneity.fedsc import build_prototypes
from flcore.heterogeneity.fedsc_diagnostics import save_embeddings, save_landscape
from flcore.heterogeneity.results import result_directory
from flcore.servers.serverbase import Server
from flcore.trainmodel.models import BaseHeadSplit


class FedSC(Server):
    def __init__(self, args, times):
        if not callable(getattr(args.model, 'forward_with_features', None)):
            head = getattr(args.model, 'fc', None)
            if not isinstance(head, nn.Linear):
                raise ValueError('FedSC requires a model with forward_with_features or a linear fc head.')
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, head)

        super().__init__(args, times)
        if min(self.global_rounds, self.eval_gap, self.local_epochs, self.num_join_clients) < 1:
            raise ValueError('FedSC requires positive rounds, evaluation interval, local epochs and participants.')

        self.set_slow_clients()
        # Client initialization resets the torch seed in the base class.
        with torch.random.fork_rng():
            self.set_clients(clientFedSC)
        self.scenario = args.scenario
        if any(client.train_samples == 0 for client in self.clients):
            raise ValueError('FedSC requires a nonempty training partition for every client.')

        self.reference = ({}, {})
        self.neighbors = args.fedsc_neighbors
        self.use_semantics = not args.fedsc_no_semantics
        self.eval_rounds = []
        self.Budget = []

    @torch.no_grad()
    def aggregate_parameters(self):
        states = [model.state_dict() for model in self.uploaded_models]
        averaged = {}
        for name, value in states[0].items():
            # Upstream arithmetic averages integer buffers before casting on load.
            dtype = value.dtype if value.is_floating_point() or value.is_complex() else torch.float64
            mean = torch.zeros_like(value, dtype=dtype)
            for weight, state in zip(self.uploaded_weights, states):
                mean.add_(state[name].to(dtype), alpha=weight)
            averaged[name] = mean
        self.global_model.load_state_dict(averaged)

    def train(self):
        diagnostics = None
        if self.args.fedsc_plot_samples or self.args.fedsc_landscape_points:
            diagnostics = result_directory(self)
        self.send_models()
        for round_index in range(1, self.global_rounds + 1):
            start = time.perf_counter()
            collect_landscape = self.args.fedsc_landscape_points and round_index <= 2
            if collect_landscape:
                before_round = {name: param.detach().clone() for name, param in self.global_model.named_parameters()}
            self.selected_clients = self.select_clients()
            updates = [client.train(self.reference) for client in self.selected_clients]
            self.receive_models()
            if self.uploaded_ids:
                if self.dlg_eval and round_index % self.dlg_gap == 0:
                    self.call_dlg(round_index)
                self.aggregate_parameters()
                if self.use_semantics:
                    accepted = set(self.uploaded_ids)
                    self.reference = build_prototypes(
                        [update for update in updates if update.client_id in accepted],
                        self.num_classes, self.neighbors,
                    )
                if collect_landscape:
                    try:
                        save_landscape(self, diagnostics / f'landscape-{round_index}.npz',
                                       self.args.fedsc_landscape_points, limit=128, before_round=before_round)
                    except OSError as error:
                        warnings.warn(f'Could not save FedSC landscape for round {round_index}: {error}')
            self.send_models()

            should_stop = False
            if round_index % self.eval_gap == 0 or round_index == self.global_rounds:
                print(f'\n-------------Round number: {round_index}-------------')
                print('\nEvaluate global model')
                self.evaluate()
                self.eval_rounds.append(round_index)
                should_stop = self.auto_break and self.check_done(
                    acc_lss=[self.rs_test_acc], top_cnt=self.top_cnt,
                )

            self.Budget.append(time.perf_counter() - start)
            print('-' * 25, 'time cost', '-' * 25, self.Budget[-1])
            if should_stop:
                break

        print(f'\nFinal accuracy: {self.rs_test_acc[-1]:.4f}')
        print('\nBest accuracy.')
        print(max(self.rs_test_acc))
        print('\nAverage time cost per round.')
        print(sum(self.Budget) / len(self.Budget))
        self.save_global_model(filename=None if self.use_semantics else 'FedSC_FedAvg_control_server.pt')
        self.save_results()
        if self.args.fedsc_plot_samples:
            try:
                save_embeddings(self, diagnostics / 'embeddings.npz', self.args.fedsc_plot_samples)
            except OSError as error:
                warnings.warn(f'Could not save FedSC embeddings: {error}')

        if self.num_new_clients:
            self.eval_new_clients = True
            self.set_new_clients(clientFedSC)
            print('\nEvaluate new clients')
            self.evaluate()
