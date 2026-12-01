"""ULRL target identification only: native unlearning epochs and MAD class rows."""
from argparse import Namespace
import math
from pathlib import Path

META = {'cifar10': (10, 32, 50000), 'cifar100': (100, 32, 50000),
        'tiny': (200, 64, 100000), 'gtsrb': (43, 32, 39209)}


class TrustedImages:
    """Explicit transforms and the native five-field clean training format."""
    def __init__(self, raw, indices, transform):
        self.raw, self.indices, self.transform = raw, list(indices), transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        original = self.indices[index]
        image, label = self.raw[original][:2]
        label = int(label)
        return self.transform(image), label, original, 0, label


def clean_training_data(dataset, data_root):
    """Build the original clean TRAIN split only; no clean/bd test loader."""
    from utils.aggregate_block.dataset_and_transform_generate import get_transform
    directory = Path(data_root)
    if directory.name != dataset:
        directory /= dataset
    if dataset in ('cifar10', 'cifar100'):
        from torchvision.datasets import CIFAR10, CIFAR100
        factory = CIFAR10 if dataset == 'cifar10' else CIFAR100
        raw = factory(str(directory), train=True, download=False)
    elif dataset == 'tiny':
        from dataset.Tiny import TinyImageNet
        raw = TinyImageNet(str(directory), split='train', download=False)
    elif dataset == 'gtsrb':
        from dataset.GTSRB import GTSRB
        raw = GTSRB(str(directory), train=True)
    else:
        raise ValueError('Unsupported dataset: ' + dataset)
    _, size, total = META[dataset]
    if len(raw) != total:
        raise ValueError('Clean training size differs: %s != %s' % (len(raw), total))
    return raw, get_transform(dataset, size, size, train=True)


def strict_model(raw):
    from utils.aggregate_block.model_trainer_generate import generate_cls_model
    model = generate_cls_model(raw['model_name'], raw['num_classes'])
    normalized = {}
    for key, tensor in raw['model'].items():
        name = key[7:] if key.startswith('module.') else key
        if name in normalized:
            raise ValueError('Duplicate model key after prefix normalization')
        normalized[name] = tensor
    model.load_state_dict(normalized, strict=True)
    return model


def mad_candidates(before, after):
    """Same torch.median / 1.4826 / 3.5 / first-two rule as defense/ulrl.py."""
    import torch
    changes = (after.detach().cpu() - before.detach().cpu()).abs().sum(dim=1)
    if not torch.isfinite(changes).all():
        raise ValueError('Non-finite classifier weight changes')
    median = torch.median(changes)
    mad = torch.median(torch.abs(changes - median))
    scores = torch.abs((changes - median) / (1.4826 * mad))
    all_candidates = torch.where((scores > 3.5) & (changes > median))[0].tolist()
    return {'neuron_indices': all_candidates[:2], 'untruncated_candidates': all_candidates,
            'absolute_weight_changes_per_class': changes.tolist(),
            'mad_z_scores': [float(v) if math.isfinite(float(v)) else None for v in scores],
            'mad_is_zero': bool(mad == 0), 'mad': float(mad), 'median_change': float(median)}


def localize(model, trainloader, cfg, device, output):
    """No original attack labels/test inputs accepted by this fitting function."""
    import torch
    import torch.nn as nn
    from utils.aggregate_block.train_settings_generate import argparser_opt_scheduler
    from utils.defense_utils.ulrl.trainers import UnlearningTrainer
    from utils.trainer_cls import all_acc

    model = model.to(device)
    model.train()
    model.requires_grad_()
    heads = [(name, layer) for name, layer in model.named_modules() if isinstance(layer, nn.Linear)]
    if not heads:
        raise ValueError('ULRL needs an output linear classifier')
    head_name, head = heads[-1]
    before = head.weight.detach().cpu().clone()
    args = Namespace(**cfg, lr=cfg['unlearning_lr'])
    optimizer, scheduler = argparser_opt_scheduler(model, args)
    trainer = UnlearningTrainer(model, cfg['clean_threshold'])
    trainer.set_with_dataloader(trainloader, {}, nn.CrossEntropyLoss(), optimizer, scheduler,
                                torch.device(device), cfg['amp'], 0, str(output), 'unlearn',
                                prefetch=False, non_blocking=True)
    history = []
    for epoch in range(cfg['unlearning_epochs']):
        # Execute the existing port's unchanged batch ascent and epoch scheduler.
        loss, predictions, labels, _, _, _ = trainer.train_one_epoch_on_mix(verbose=1)
        accuracy = float(all_acc(predictions, labels))
        if not math.isfinite(loss) or not math.isfinite(accuracy):
            raise ValueError('Non-finite unlearning diagnostics')
        row = {'epoch': epoch + 1, 'clean_train_loss': loss, 'clean_train_acc': accuracy}
        history.append(row)
        trainer.agg(row)
        trainer.agg_save_dataframe()
        print('ULRL TARGET epoch %d/%d | clean TRAIN ACC %.2f%% | loss %.6f' %
              (epoch + 1, cfg['unlearning_epochs'], 100 * accuracy, loss), flush=True)
        if accuracy <= cfg['clean_threshold']:
            break
    result = mad_candidates(before, head.weight)
    result.update(classifier_name=head_name, history=history,
                  unlearning_epochs_completed=len(history),
                  stopping_threshold_reached=history[-1]['clean_train_acc'] <= cfg['clean_threshold'],
                  clean_test_used=False, bd_test_used=False, relearning_executed=False)
    return result
