"""Train GRP from declared-source complete matches, split by original match seed."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .grp import file_sha256, read_records, split_records
from .models.grp import GRP_FEATURE_VERSION, GlobalRewardPredictor


def record_loss(model, record):
    x = torch.tensor(record['features'], dtype=torch.float32)
    y = torch.tensor(record['targets'], dtype=torch.float32).unsqueeze(1)
    # Equal weight per complete match, averaging all its seats and prefixes.
    return (model(x)-y).square().mean()


def train(data_path, output, epochs=10, hidden_size=32, learning_rate=1e-3, seed=0):
    if epochs < 1 or hidden_size < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError('invalid GRP training configuration')
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    records = read_records(data_path)
    training, validation = split_records(records, seed=seed)
    model = GlobalRewardPredictor(hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for index in torch.randperm(len(training)).tolist():
            optimizer.zero_grad(set_to_none=True)
            loss = record_loss(model, training[index])
            if not torch.isfinite(loss):
                raise RuntimeError('non-finite GRP loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach())
        model.eval()
        with torch.inference_mode():
            val = float(torch.stack([record_loss(model, r) for r in validation]).mean())
        history.append({'epoch': epoch+1, 'train_mse': total/len(training), 'validation_mse': val})
    bundle = {'version': 1, 'feature_version': GRP_FEATURE_VERSION, 'hidden_size': hidden_size,
              'model': model.state_dict(), 'player_counts': sorted({r['player_count'] for r in training}),
              'provenance': {'source_path': str(data_path), 'source_sha256': file_sha256(data_path),
                             'sources': sorted({r['source'] for r in records}),
                             'train_groups': sorted({r['split_group'] for r in training}),
                             'validation_groups': sorted({r['split_group'] for r in validation}),
                             'seed': seed, 'epochs': epochs, 'high_level_human_pretraining': False},
              'history': history}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, output)
    report = {k: v for k, v in bundle.items() if k != 'model'}
    output.with_suffix('.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--hidden-size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    report = train(args.data, args.output, args.epochs, args.hidden_size, seed=args.seed)
    print(json.dumps({'epochs': args.epochs, **report['history'][-1], 'provenance': report['provenance']}))


if __name__ == '__main__':
    main()
