import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone


BJT = timezone(timedelta(hours=8))


def now_bjt():
    return datetime.now(BJT).strftime('%Y-%m-%d %H:%M')


def run_stage(stage):
    cmd = [
        sys.executable,
        'supervised_rich_v2.py',
        '--data-dir', stage['data_dir'],
        '--checkpoint-dir', stage['checkpoint_dir'],
        '--epochs', str(stage['epochs']),
        '--batch-size', str(stage['batch_size']),
        '--split-ratio', str(stage['split_ratio']),
        '--lr', str(stage['lr']),
        '--weight-decay', str(stage['weight_decay']),
        '--width', str(stage['width']),
        '--blocks', str(stage['blocks']),
        '--dropout', str(stage['dropout']),
        '--device', stage['device'],
        '--num-workers', str(stage['num_workers']),
        '--save-every', str(stage['save_every']),
        '--label-smoothing', str(stage['label_smoothing']),
        '--grad-clip', str(stage['grad_clip']),
        '--seed', str(stage['seed']),
    ]
    if stage.get('init_checkpoint'):
        cmd.extend(['--init-checkpoint', stage['init_checkpoint']])
    if stage.get('best_acc', -1) >= 0:
        cmd.extend(['--best-acc', str(stage['best_acc'])])
    if stage.get('suit_augment'):
        cmd.append('--suit-augment')
    if stage.get('data_parallel'):
        cmd.append('--data-parallel')
    if stage.get('use_sample_weights'):
        cmd.append('--use-sample-weights')
        cmd.extend(['--weight-power', str(stage.get('weight_power', 1.0))])

    os.makedirs(stage['checkpoint_dir'], exist_ok=True)
    log_path = os.path.join(stage['checkpoint_dir'], 'stage_driver.log')
    with open(log_path, 'a') as log:
        log.write('\n[%s] RUN %s\n' % (now_bjt(), ' '.join(cmd)))
        log.flush()
        subprocess.check_call(cmd, stdout=log, stderr=subprocess.STDOUT)


def main():
    parser = argparse.ArgumentParser(description='Staged rich_v2 supervised training.')
    parser.add_argument('--data-dir', default='data_rich_v2_full')
    parser.add_argument('--root-dir', default='model/checkpoint_rich_v2')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--data-parallel', action='store_true')
    parser.add_argument('--width', type=int, default=256)
    parser.add_argument('--blocks', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=1536)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=20260622)
    parser.add_argument('--use-sample-weights', action='store_true')
    parser.add_argument('--weight-power', type=float, default=1.0)
    args = parser.parse_args()

    os.makedirs(args.root_dir, exist_ok=True)
    stages = [
        {
            'name': 'stage1_aug_warm',
            'data_dir': args.data_dir,
            'checkpoint_dir': os.path.join(args.root_dir, 'stage1_aug_warm'),
            'epochs': 5,
            'batch_size': args.batch_size,
            'split_ratio': 0.9,
            'lr': 3e-4,
            'weight_decay': 2e-4,
            'width': args.width,
            'blocks': args.blocks,
            'dropout': 0.20,
            'device': args.device,
            'data_parallel': args.data_parallel,
            'num_workers': args.num_workers,
            'save_every': 0,
            'label_smoothing': 0.03,
            'grad_clip': 5.0,
            'seed': args.seed,
            'suit_augment': True,
            'use_sample_weights': args.use_sample_weights,
            'weight_power': args.weight_power,
        },
        {
            'name': 'stage2_aug_refine',
            'data_dir': args.data_dir,
            'checkpoint_dir': os.path.join(args.root_dir, 'stage2_aug_refine'),
            'epochs': 4,
            'batch_size': args.batch_size,
            'split_ratio': 0.9,
            'lr': 8e-5,
            'weight_decay': 1e-4,
            'width': args.width,
            'blocks': args.blocks,
            'dropout': 0.14,
            'device': args.device,
            'data_parallel': args.data_parallel,
            'num_workers': args.num_workers,
            'save_every': 0,
            'label_smoothing': 0.015,
            'grad_clip': 5.0,
            'seed': args.seed + 1,
            'suit_augment': True,
            'use_sample_weights': args.use_sample_weights,
            'weight_power': args.weight_power,
        },
        {
            'name': 'stage3_clean_polish',
            'data_dir': args.data_dir,
            'checkpoint_dir': os.path.join(args.root_dir, 'stage3_clean_polish'),
            'epochs': 3,
            'batch_size': args.batch_size,
            'split_ratio': 0.9,
            'lr': 2e-5,
            'weight_decay': 5e-5,
            'width': args.width,
            'blocks': args.blocks,
            'dropout': 0.08,
            'device': args.device,
            'data_parallel': args.data_parallel,
            'num_workers': args.num_workers,
            'save_every': 0,
            'label_smoothing': 0.0,
            'grad_clip': 5.0,
            'seed': args.seed + 2,
            'suit_augment': False,
            'use_sample_weights': args.use_sample_weights,
            'weight_power': args.weight_power,
        },
    ]
    stages[1]['init_checkpoint'] = os.path.join(stages[0]['checkpoint_dir'], 'best.pkl')
    stages[2]['init_checkpoint'] = os.path.join(stages[1]['checkpoint_dir'], 'best.pkl')

    summary = {
        'start_bjt': now_bjt(),
        'root_dir': args.root_dir,
        'width': args.width,
        'blocks': args.blocks,
        'use_sample_weights': args.use_sample_weights,
        'weight_power': args.weight_power,
        'stages': stages,
    }
    with open(os.path.join(args.root_dir, 'stage_plan.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    for stage in stages:
        print('[%s] starting %s' % (now_bjt(), stage['name']), flush=True)
        run_stage(stage)
        print('[%s] finished %s' % (now_bjt(), stage['name']), flush=True)

    summary['finished_bjt'] = now_bjt()
    summary['final_checkpoint'] = os.path.join(stages[-1]['checkpoint_dir'], 'best.pkl')
    with open(os.path.join(args.root_dir, 'stage_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    stage_log = os.environ.get('RICH_V2_STAGE_LOG')
    if stage_log:
        with open(stage_log, 'a') as f:
            f.write(
                '\n- `%s` - rich_v2 staged training finished - root `%s`, final checkpoint `%s`\n'
                % (now_bjt(), args.root_dir, summary['final_checkpoint'])
            )


if __name__ == '__main__':
    main()
