"""Split a network into its feature map f and its final classifier."""
import torch
import torch.nn as nn


def get_classifier(model: nn.Module) -> nn.Module:
    """The module that maps features f(x) to logits."""
    head = getattr(model, "fc", None)
    if head is None:
        head = getattr(getattr(model, "backbone", None), "fc", None)
    if head is None:
        raise ValueError(f"{type(model).__name__} exposes no final classifier")
    return head


def feature_dim(model: nn.Module) -> int:
    for module in get_classifier(model).modules():
        if isinstance(module, nn.Linear):
            return module.in_features
    raise ValueError("the classifier contains no linear layer")


def split_batch(batch, device):
    """Return (model inputs as a tuple, targets) for image, tabular, or text batches."""
    if len(batch) == 3:  # text: (target, tokens, offsets)
        target, tokens, offsets = batch
        return (tokens.to(device), offsets.to(device)), target.to(device)
    data, target = batch
    return (data.to(device),), target.to(device)


@torch.no_grad()
def extract_features(model: nn.Module, loader, device):
    """Features f(x) and labels for every sample of `loader`, in eval mode."""
    captured = []
    hook = get_classifier(model).register_forward_pre_hook(
        lambda _module, args: captured.append(args[0].detach().cpu()))
    was_training = model.training
    model.eval()
    labels = []
    try:
        for batch in loader:
            inputs, target = split_batch(batch, device)
            if target.numel() == 0:
                continue
            model(*inputs)
            labels.append(target.detach().cpu())
    finally:
        hook.remove()
        model.train(was_training)
    if not labels:
        return torch.empty(0, feature_dim(model)), torch.empty(0, dtype=torch.long)
    return torch.cat(captured), torch.cat(labels)
