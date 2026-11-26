"""Global HERAFL: prototype-regularized training and semantic summaries."""
import time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from flcore.clients.clientfedload import clientFedLoad
from flcore.heterogeneity.semantic import extract, wire_bytes


class clientHERAFL(clientFedLoad):
    def training_loss(self, x, y):
        reference = getattr(self, 'alignment_targets', {})
        if not reference:
            return super().training_loss(x, y)
        logits, features = self.model.forward_with_features(x)
        labels = [label for label in y.unique().tolist() if label in reference]
        if not labels:
            return self.loss(logits, y)
        mask = torch.zeros_like(y, dtype=torch.bool)
        targets = torch.zeros_like(features)
        for label in labels:
            selected = y == label
            mask |= selected
            targets[selected] = reference[label]
        # Mean normalized squared distance, summed over feature coordinates.
        # Its scale is independent of the representation dimension.
        alignment = (F.normalize(features[mask], dim=1)-targets[mask]).square().sum(1).mean()
        samples = int(mask.sum())
        self.alignment_sum += alignment.detach().item()*samples
        self.alignment_samples += samples
        return self.loss(logits, y) + self.global_align_weight*alignment

    def record_resources(self, compute_time):
        super().record_resources(compute_time)
        indices = getattr(self.model, 'semantic_input_indices', None)
        if indices is None:
            return
        # DNN needs its input-coordinate map at the receiver; server keeps it for upload.
        size = indices.numel() * indices.element_size()
        stats = self.round_stats
        seconds = size * 8 / (stats['throughput_mbps'] * 1_000_000)
        energy = seconds * self.profile.get('e_down_w', self.profile.get('e_down', .5))
        stats['coordinate_download_bytes'] = size
        stats['download_bytes'] += size
        stats['download_time'] += seconds
        stats['download_energy'] += energy
        stats['round_time'] += seconds
        stats['energy_consumption'] += energy
        stats['total_communication_bytes'] += size

    def train(self):
        self.alignment_sum, self.alignment_samples = 0., 0
        weight = getattr(self, 'global_align_weight', 0.)
        self.alignment_targets = {
            label: F.normalize(vector.detach().to(self.device), dim=0)
            for label, vector in getattr(getattr(self, 'semantic_snapshot', None), 'prototypes', {}).items()
            if weight and vector.norm() > 1e-12}
        try:
            super().train()
        finally:
            self.alignment_targets = {}
        if not getattr(self, 'semantic_collect', False):
            return
        self._synchronize()
        start = time.perf_counter()
        loader = DataLoader(self.load_train_data().dataset, batch_size=self.batch_size,
                            shuffle=False, drop_last=False)
        self.semantic_payload = extract(self.model, loader, self.num_classes, self.id,
                                        self.semantic_round, self.retention,
                                        self.semantic_snapshot, self.device)
        self._synchronize()
        duration = time.perf_counter() - start
        training_time = self.round_stats['compute_time']
        self.train_time_cost['total_cost'] += duration
        self.record_resources(training_time + duration)
        stats = self.round_stats
        down, up = wire_bytes(self.semantic_snapshot), wire_bytes(self.semantic_payload)
        stats.update(training_time=training_time, semantic_extraction_time=duration,
                     prototype_alignment_weight=weight,
                     prototype_alignment_loss=self.alignment_sum/max(self.alignment_samples, 1),
                     prototype_alignment_samples=self.alignment_samples,
                     parameter_download_bytes=stats['download_bytes']-stats.get('coordinate_download_bytes', 0), parameter_upload_bytes=stats['upload_bytes'],
                     semantic_download_bytes=down, semantic_upload_bytes=up,
                     semantic_indicators=self.semantic_payload.indicators,
                     semantic_valid=self.semantic_payload.valid,
                     semantic_reference_round=self.semantic_snapshot.round,
                     semantic_reference_age=self.semantic_round-self.semantic_snapshot.round)
        for direction, size in (('download', down), ('upload', up)):
            seconds = size * 8 / (stats['throughput_mbps'] * 1_000_000)
            power = 'e_down' if direction == 'download' else 'e_up'
            energy = seconds * self.profile.get(power + '_w', self.profile.get(power, .5))
            stats[direction + '_bytes'] += size
            stats[direction + '_time'] += seconds
            stats[direction + '_energy'] += energy
            stats['round_time'] += seconds
            stats['energy_consumption'] += energy
            stats['total_communication_bytes'] += size

    def training_class_ids(self):
        if not hasattr(self, '_training_class_ids'):
            # Use the actual local training set, including few-shot filtering.
            self._training_class_ids = sorted({int(y) for _, y in self.load_train_data().dataset})
        return self._training_class_ids

    def local_accuracy_metrics(self):
        """Measure the trained local submodel before global aggregation.

        Absent means absent from this UE's training data. The downloaded global
        weights may already contain knowledge from other clients.
        """
        seen_ids = torch.tensor(self.training_class_ids(), device=self.device)
        seen_correct = seen_samples = absent_correct = absent_samples = 0
        self.model.eval()
        with torch.no_grad():
            for x, y in self.load_test_data():
                x, y = x.to(self.device), y.to(self.device)
                correct = self.model(x).argmax(1) == y
                seen = torch.isin(y, seen_ids)
                seen_samples += int(seen.sum())
                absent_samples += int((~seen).sum())
                seen_correct += int((correct & seen).sum())
                absent_correct += int((correct & ~seen).sum())
        self.round_stats.update(
            local_seen_correct=seen_correct, local_seen_samples=seen_samples,
            local_seen_accuracy=seen_correct / seen_samples if seen_samples else None,
            local_absent_correct=absent_correct, local_absent_samples=absent_samples,
            local_absent_accuracy=absent_correct / absent_samples if absent_samples else None,
            local_train_class_count=len(seen_ids))
        if getattr(self, 'validation_fraction', 0.0) or self.fedsc_protocol:
            return super().local_accuracy_metrics()
        return seen_correct + absent_correct, seen_samples + absent_samples
