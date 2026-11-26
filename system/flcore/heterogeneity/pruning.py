"""Structured L1 pruning of native PFLlib models (PyTorch NCHW layout)."""
import copy
import math
import torch
from torch import nn
from flcore.trainmodel.mininet_models import MininetCNN
from flcore.trainmodel.vgg import VGG11, VGG16
from flcore.trainmodel.resnet import BasicBlock, ResNet
from flcore.trainmodel.models import FedAvgCNN, DNN, Mclr_Logistic


def validate_model(model):
    if type(model) is ResNet and all(type(block) is BasicBlock for block in model.layers):
        return
    if type(model) not in (FedAvgCNN, DNN, Mclr_Logistic, MininetCNN, VGG11, VGG16):
        raise ValueError('FedLoad/HERAFL support native CNN (FedAvgCNN), DNN, MLR, MininetCNN, VGG11, VGG16 and basic-block ResNet models.')


def prune_resnet(model, retention, device):
    """Share channel indices wherever the residual and shortcut paths meet."""
    result = copy.deepcopy(model)
    if device is not None:
        result.to(device)
    coordinates = {}

    def channels(layer, prune=True):
        weight = layer.weight.detach()
        if not prune or retention == 1:
            return torch.arange(weight.shape[0], device=weight.device)
        scores = weight.abs().flatten(1).sum(1)
        count = max(1, math.floor(len(scores) * retention))
        return scores.argsort(descending=True, stable=True)[:count].sort().values

    def slice_layer(name, outputs, inputs=None):
        layer = result.get_submodule(name)
        axes = (outputs,) if inputs is None else (outputs, inputs)
        for key, parameter in layer.named_parameters(recurse=False):
            indices = axes if key == 'weight' else (outputs,)
            value = parameter.detach().index_select(0, outputs)
            if len(indices) == 2:
                value = value.index_select(1, inputs)
            setattr(layer, key, nn.Parameter(value))
            coordinates[f'{name}.{key}'] = indices
        if isinstance(layer, nn.BatchNorm2d):
            layer.num_features = len(outputs)
            for key in ('running_mean', 'running_var'):
                value = getattr(layer, key)
                if value is not None:
                    setattr(layer, key, value.index_select(0, outputs))
                    coordinates[f'{name}.{key}'] = (outputs,)
            if layer.num_batches_tracked is not None:
                coordinates[f'{name}.num_batches_tracked'] = ()
        elif isinstance(layer, nn.Conv2d):
            layer.in_channels, layer.out_channels = len(inputs), len(outputs)
        elif isinstance(layer, nn.Linear):
            layer.in_features, layer.out_features = len(inputs), len(outputs)

    previous = channels(result.conv1)
    slice_layer('conv1', previous, torch.arange(result.conv1.in_channels, device=previous.device))
    slice_layer('bn1', previous)
    for index, block in enumerate(result.layers):
        prefix = f'layer_{index}'
        hidden = channels(block.conv1)
        outputs = previous if block.downsample is None else channels(block.conv2)
        slice_layer(f'{prefix}.conv1', hidden, previous)
        slice_layer(f'{prefix}.bn2', hidden)
        slice_layer(f'{prefix}.conv2', outputs, hidden)
        slice_layer(f'{prefix}.bn3', outputs)
        if block.downsample is not None:
            slice_layer(f'{prefix}.downsample.0', outputs, previous)
            slice_layer(f'{prefix}.downsample.1', outputs)
        previous = outputs
    slice_layer('fc', channels(result.fc, prune=False), previous)
    return result, coordinates


def prune_model(model, retention, device=None, preserve_representation=False):
    """Return a physically smaller model and parameter coordinates for recovery."""
    validate_model(model)
    if not math.isfinite(retention) or not 0 < retention <= 1:
        raise ValueError('Retention must be in (0, 1].')
    if preserve_representation and type(model) not in (FedAvgCNN, DNN, VGG11, VGG16):
        raise ValueError("Semantic representation preservation supports only FedAvgCNN, DNN, VGG11 and VGG16.")
    if type(model) is ResNet:
        return prune_resnet(model, retention, device)
    # Copy module structure, but avoid cloning full weights before replacing
    # every supported Conv/Linear parameter with its selected sub-tensor.
    # Do not move this temporary structure: parameters still alias the source.
    result = copy.deepcopy(model, {id(p): p for p in model.parameters()})
    layers = [(name, layer) for name, layer in model.named_modules()
              if isinstance(layer, (nn.Conv2d, nn.Linear))]
    coordinates = {}
    previous = None
    previous_layer = None
    for index, (name, layer) in enumerate(layers):
        weight = layer.weight.detach().to(device) if device is not None else layer.weight.detach()
        outputs = torch.arange(weight.shape[0], device=weight.device)
        if index < len(layers) - (2 if preserve_representation else 1):
            importance = weight.abs().flatten(1).sum(1)
            outputs = torch.argsort(importance, descending=True, stable=True)[
                :max(1, math.floor(len(outputs) * retention))].sort().values
        inputs = torch.arange(weight.shape[1], device=weight.device)
        if previous is not None:
            if isinstance(previous_layer, nn.Conv2d) and isinstance(layer, nn.Linear):
                # PyTorch flatten orders all spatial positions of each channel together.
                channels = previous_layer.out_channels
                if layer.in_features % channels:
                    raise ValueError('Conv-to-linear dimensions are not divisible by channels.')
                spatial = layer.in_features // channels
                inputs = (previous[:, None] * spatial + torch.arange(
                    spatial, device=weight.device)[None, :]).flatten()
            else:
                inputs = previous
        if preserve_representation and type(model) is DNN and index == 0:
            inputs = torch.argsort(weight.abs().sum(0), descending=True, stable=True)[:max(1, math.floor(weight.shape[1] * retention))].sort().values
            result.register_buffer("semantic_input_indices", inputs.clone(), persistent=False)
        target = result.get_submodule(name)
        target.weight = nn.Parameter(weight.index_select(0, outputs).index_select(1, inputs))
        coordinates[name + '.weight'] = (outputs, inputs)
        if layer.bias is not None:
            target.bias = nn.Parameter(layer.bias.detach().to(weight.device).index_select(0, outputs))
            coordinates[name + '.bias'] = (outputs,)
        if isinstance(target, nn.Conv2d):
            target.in_channels, target.out_channels = len(inputs), len(outputs)
        else:
            target.in_features, target.out_features = len(inputs), len(outputs)
        previous, previous_layer = outputs, layer
    if device is not None:
        result.to(device)
    return result, coordinates


def recover_model(submodel, coordinates, template):
    """Scatter trained values and coverage masks into the original dimensions."""
    values, masks = {}, {}
    for name, parameter in template.named_parameters():
        values[name] = torch.zeros_like(parameter)
        masks[name] = torch.zeros_like(parameter)
        axes = coordinates[name]
        if len(axes) == 2:
            indices = (axes[0][:, None], axes[1][None, :])
        else:
            indices = axes
        values[name][indices] = submodel.get_parameter(name).detach()
        masks[name][indices] = 1
    return values, masks


def aggregate_submodels(template, updates):
    """Aggregate on CPU one layer at a time, preserving uncovered coordinates.

    Only the resulting global model returns to the template device. No dense
    per-client recovery tensors or masks are allocated on the GPU.
    """
    result = copy.deepcopy(template).cpu()
    destination = next(template.parameters()).device
    with torch.no_grad():
        states = [(model.state_dict(), coordinates, samples) for model, coordinates, samples in updates]
        tensors = dict(result.named_parameters())
        if type(result) is ResNet:
            tensors.update(result.named_buffers())
        for name, parameter in tensors.items():
            dtype = parameter.dtype if parameter.is_floating_point() else torch.float64
            numerator = torch.zeros_like(parameter, dtype=dtype)
            denominator = torch.zeros_like(numerator)
            for state, coordinates, samples in states:
                if samples <= 0:
                    continue
                axes = tuple(axis.cpu() for axis in coordinates[name])
                indices = (axes[0][:, None], axes[1][None, :]) if len(axes) == 2 else axes
                values = state[name].cpu().to(dtype)
                numerator[indices] += values * float(samples)
                denominator[indices] += float(samples)
            covered = denominator > 0
            parameter[covered] = (numerator[covered] / denominator[covered]).to(parameter.dtype)
            del numerator, denominator, covered
    return result.to(destination)
