import argparse
import importlib.util
import json
import os
import random
import time

import numpy as np
import torch

from botzone_v3 import load_policy
from feature import FeatureAgent
from policy import Strategy, choose_action
from rich_feature import build_rich_v1
from rich_feature_v2 import build_rich_v2
from supervised_hybrid_v1 import HybridV1Policy
from supervised_rich_v1 import RichV1Policy
from supervised_rich_v2 import RichV2Policy


def _load_env_class():
    rl_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'RL'))
    env_path = os.path.join(rl_dir, 'env.py')
    spec = importlib.util.spec_from_file_location('rl_env_for_any_matchup', env_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MahjongGBEnv


class PolicyWrapper:
    def __init__(
        self,
        kind,
        checkpoint,
        device,
        width=128,
        blocks=4,
        dropout=0.08,
        resnet_blocks=10,
        legacy_width=128,
        legacy_blocks=4,
        fusion_width=1024,
        ensemble_weights='',
    ):
        self.kind = kind
        self.device = device
        self.ensemble_weights = None
        if kind == 'rich':
            model = RichV1Policy(width=width, blocks=blocks, dropout=dropout).to(device)
            state = torch.load(checkpoint, map_location='cpu')
            model.load_state_dict(state, strict=True)
            self.model = model.to(device).eval()
        elif kind == 'rich_v2':
            model = RichV2Policy(width=width, blocks=blocks, dropout=dropout).to(device)
            state = torch.load(checkpoint, map_location='cpu')
            model.load_state_dict(state, strict=True)
            self.model = model.to(device).eval()
        elif kind == 'rich_v2_ensemble':
            checkpoints = [part for part in checkpoint.split(',') if part]
            if len(checkpoints) < 2:
                raise ValueError('rich_v2_ensemble checkpoint must be comma-separated paths')
            if ensemble_weights:
                weights = [float(part) for part in ensemble_weights.split(',') if part]
                if len(weights) != len(checkpoints):
                    raise ValueError('ensemble weight count must match checkpoints')
                total = sum(weights)
                if total <= 0:
                    raise ValueError('ensemble weights must sum positive')
                self.ensemble_weights = [w / total for w in weights]
            else:
                self.ensemble_weights = [1.0 / len(checkpoints)] * len(checkpoints)
            models = []
            for ckpt_path in checkpoints:
                model = RichV2Policy(width=width, blocks=blocks, dropout=dropout).to(device)
                state = torch.load(ckpt_path, map_location='cpu')
                model.load_state_dict(state, strict=True)
                models.append(model.to(device).eval())
            self.model = torch.nn.ModuleList(models)
        elif kind == 'hybrid':
            model = HybridV1Policy(
                rich_width=width,
                legacy_width=legacy_width,
                rich_blocks=blocks,
                legacy_blocks=legacy_blocks,
                fusion_width=fusion_width,
                dropout=dropout,
            ).to(device)
            state = torch.load(checkpoint, map_location='cpu')
            model.load_state_dict(state, strict=True)
            self.model = model.to(device).eval()
        elif kind == 'resnet':
            self.model = load_policy([checkpoint], [resnet_blocks]).to(device).eval()
        else:
            raise ValueError('unknown policy kind %s' % kind)

    def logits(self, state):
        with torch.no_grad():
            if self.kind == 'rich':
                rich_obs = build_rich_v1(state.get('rich_state'))
                logits = self.model({
                    'is_training': False,
                    'obs': {
                        'observation': torch.from_numpy(np.expand_dims(rich_obs, 0)).to(self.device),
                        'action_mask': torch.from_numpy(np.expand_dims(state['action_mask'], 0)).to(self.device),
                    },
                })
            elif self.kind == 'rich_v2':
                rich_obs = build_rich_v2(state.get('rich_state'))
                logits = self.model({
                    'is_training': False,
                    'obs': {
                        'observation': torch.from_numpy(np.expand_dims(rich_obs, 0)).to(self.device),
                        'action_mask': torch.from_numpy(np.expand_dims(state['action_mask'], 0)).to(self.device),
                    },
                })
            elif self.kind == 'rich_v2_ensemble':
                rich_obs = build_rich_v2(state.get('rich_state'))
                batch = {
                    'is_training': False,
                    'obs': {
                        'observation': torch.from_numpy(np.expand_dims(rich_obs, 0)).to(self.device),
                        'action_mask': torch.from_numpy(np.expand_dims(state['action_mask'], 0)).to(self.device),
                    },
                }
                logits = None
                for model, weight in zip(self.model, self.ensemble_weights):
                    model_logits = model(batch)
                    weighted_logits = model_logits * weight
                    logits = weighted_logits if logits is None else logits + weighted_logits
            elif self.kind == 'hybrid':
                rich_obs = build_rich_v1(state.get('rich_state'))
                legacy_obs = rich_obs[:6]
                logits = self.model({
                    'is_training': False,
                    'obs': {
                        'rich_observation': torch.from_numpy(np.expand_dims(rich_obs, 0)).to(self.device),
                        'legacy_observation': torch.from_numpy(np.expand_dims(legacy_obs, 0)).to(self.device),
                        'action_mask': torch.from_numpy(np.expand_dims(state['action_mask'], 0)).to(self.device),
                    },
                })
            else:
                logits = self.model({
                    'is_training': False,
                    'apply_mask': False,
                    'obs': {
                        'observation': torch.from_numpy(np.expand_dims(state['observation'], 0)).to(self.device),
                        'action_mask': torch.from_numpy(np.expand_dims(state['action_mask'], 0)).to(self.device),
                    },
                })
        return logits.detach().cpu().flatten()


def evaluate(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.torch_threads)
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    device = torch.device(args.device)

    candidate = PolicyWrapper(
        args.candidate_kind,
        args.candidate_checkpoint,
        device,
        width=args.candidate_width,
        blocks=args.candidate_blocks,
        dropout=args.candidate_dropout,
        resnet_blocks=args.candidate_resnet_blocks,
        legacy_width=args.candidate_legacy_width,
        legacy_blocks=args.candidate_legacy_blocks,
        fusion_width=args.candidate_fusion_width,
        ensemble_weights=args.candidate_ensemble_weights,
    )
    baseline = PolicyWrapper(
        args.baseline_kind,
        args.baseline_checkpoint,
        device,
        width=args.baseline_width,
        blocks=args.baseline_blocks,
        dropout=args.baseline_dropout,
        resnet_blocks=args.baseline_resnet_blocks,
        legacy_width=args.baseline_legacy_width,
        legacy_blocks=args.baseline_legacy_blocks,
        fusion_width=args.baseline_fusion_width,
        ensemble_weights=args.baseline_ensemble_weights,
    )
    candidate_strategy = Strategy(
        force_hu=not args.candidate_no_force_hu,
        enable_planner_bias=not args.candidate_no_planner,
        enable_discard_efficiency_bias=not args.candidate_no_planner,
    )
    baseline_strategy = Strategy(
        force_hu=not args.baseline_no_force_hu,
        enable_planner_bias=not args.baseline_no_planner,
        enable_discard_efficiency_bias=not args.baseline_no_planner,
    )

    MahjongGBEnv = _load_env_class()
    env = MahjongGBEnv(config={'agent_clz': FeatureAgent, 'duplicate': args.duplicate})
    totals = {
        'episodes': 0,
        'steps': 0,
        'terminal_games': 0,
        'illegal_actions': 0,
        'candidate_reward_sum': 0.0,
        'baseline_reward_sum': 0.0,
        'candidate_positive': 0,
        'candidate_best': 0,
        'candidate_worst': 0,
        'duration_sec': 0.0,
    }
    start = time.time()
    for episode in range(args.episodes):
        candidate_index = episode % 4 if args.rotate_seat else args.candidate_seat
        candidate_name = env.agent_names[candidate_index]
        obs = env.reset(prevalentWind=-1)
        done = False
        steps = 0
        last_rewards = None
        while not done and steps < args.max_steps:
            actions = {}
            for agent_name, state in obs.items():
                use_candidate = agent_name == candidate_name
                policy = candidate if use_candidate else baseline
                strategy = candidate_strategy if use_candidate else baseline_strategy
                logits = policy.logits(state)
                action = choose_action(logits, state['action_mask'], strategy=strategy, observation=state)
                if state['action_mask'][action] <= 0:
                    totals['illegal_actions'] += 1
                actions[agent_name] = action
            obs, rewards, done = env.step(actions)
            last_rewards = rewards
            steps += 1

        totals['episodes'] += 1
        totals['steps'] += steps
        if not last_rewards:
            continue
        values = list(last_rewards.values())
        if any(value != 0 for value in values):
            totals['terminal_games'] += 1
        candidate_reward = last_rewards[candidate_name]
        baseline_rewards = [value for name, value in last_rewards.items() if name != candidate_name]
        totals['candidate_reward_sum'] += candidate_reward
        totals['baseline_reward_sum'] += sum(baseline_rewards) / len(baseline_rewards)
        totals['candidate_positive'] += int(candidate_reward > 0)
        totals['candidate_best'] += int(candidate_reward == max(values))
        totals['candidate_worst'] += int(candidate_reward == min(values))
        if args.verbose:
            print('episode=%d seat=%d steps=%d rewards=%s' % (episode, candidate_index, steps, last_rewards))
    totals['duration_sec'] = time.time() - start
    return totals


def main():
    parser = argparse.ArgumentParser(description='Evaluate one candidate seat against three baseline seats.')
    parser.add_argument('--candidate-kind', choices=['rich', 'rich_v2', 'rich_v2_ensemble', 'resnet', 'hybrid'], required=True)
    parser.add_argument('--candidate-checkpoint', required=True)
    parser.add_argument('--baseline-kind', choices=['rich', 'rich_v2', 'rich_v2_ensemble', 'resnet', 'hybrid'], required=True)
    parser.add_argument('--baseline-checkpoint', required=True)
    parser.add_argument('--episodes', type=int, default=80)
    parser.add_argument('--max-steps', type=int, default=512)
    parser.add_argument('--seed', type=int, default=20260618)
    parser.add_argument('--torch-threads', type=int, default=1)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--duplicate', action='store_true')
    parser.add_argument('--candidate-width', type=int, default=128)
    parser.add_argument('--candidate-blocks', type=int, default=4)
    parser.add_argument('--candidate-dropout', type=float, default=0.08)
    parser.add_argument('--candidate-resnet-blocks', type=int, default=10)
    parser.add_argument('--candidate-legacy-width', type=int, default=128)
    parser.add_argument('--candidate-legacy-blocks', type=int, default=4)
    parser.add_argument('--candidate-fusion-width', type=int, default=1024)
    parser.add_argument('--candidate-ensemble-weights', default='')
    parser.add_argument('--baseline-width', type=int, default=128)
    parser.add_argument('--baseline-blocks', type=int, default=4)
    parser.add_argument('--baseline-dropout', type=float, default=0.08)
    parser.add_argument('--baseline-resnet-blocks', type=int, default=10)
    parser.add_argument('--baseline-legacy-width', type=int, default=128)
    parser.add_argument('--baseline-legacy-blocks', type=int, default=4)
    parser.add_argument('--baseline-fusion-width', type=int, default=1024)
    parser.add_argument('--baseline-ensemble-weights', default='')
    parser.add_argument('--candidate-no-planner', action='store_true')
    parser.add_argument('--baseline-no-planner', action='store_true')
    parser.add_argument('--candidate-no-force-hu', action='store_true')
    parser.add_argument('--baseline-no-force-hu', action='store_true')
    parser.add_argument('--candidate-seat', type=int, default=0)
    parser.add_argument('--rotate-seat', action='store_true', default=True)
    parser.add_argument('--report-json', default='')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()
    totals = evaluate(args)
    episodes = max(1, totals['episodes'])
    steps = max(1, totals['steps'])
    summary = {
        'candidate_kind': args.candidate_kind,
        'candidate_checkpoint': args.candidate_checkpoint,
        'baseline_kind': args.baseline_kind,
        'baseline_checkpoint': args.baseline_checkpoint,
        'candidate_no_planner': args.candidate_no_planner,
        'baseline_no_planner': args.baseline_no_planner,
        'seed': args.seed,
        'episodes': totals['episodes'],
        'device': args.device,
        'avg_steps': totals['steps'] / episodes,
        'candidate_avg_reward': totals['candidate_reward_sum'] / episodes,
        'baseline_avg_reward': totals['baseline_reward_sum'] / episodes,
        'reward_delta': (totals['candidate_reward_sum'] - totals['baseline_reward_sum']) / episodes,
        'candidate_positive_rate': totals['candidate_positive'] / episodes,
        'candidate_best_rate': totals['candidate_best'] / episodes,
        'candidate_worst_rate': totals['candidate_worst'] / episodes,
        'terminal_games': totals['terminal_games'],
        'illegal_actions': totals['illegal_actions'],
        'duration_sec': round(totals['duration_sec'], 3),
        'sec_per_step': round(totals['duration_sec'] / steps, 6),
    }
    if args.report_json:
        report_dir = os.path.dirname(args.report_json)
        if report_dir:
            os.makedirs(report_dir, exist_ok=True)
        with open(args.report_json, 'w') as f:
            json.dump(summary, f, indent=2, sort_keys=True)
    for key in [
        'episodes', 'device', 'avg_steps', 'candidate_avg_reward', 'baseline_avg_reward',
        'reward_delta', 'candidate_positive_rate', 'candidate_best_rate',
        'candidate_worst_rate', 'terminal_games', 'illegal_actions',
        'duration_sec', 'sec_per_step',
    ]:
        print('%s: %s' % (key, summary[key]))


if __name__ == '__main__':
    main()
