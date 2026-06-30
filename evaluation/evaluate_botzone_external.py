import argparse
import contextlib
import io
import json
import os
import random
import subprocess
import sys
import time

import numpy as np
import torch


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DEFAULT_ENV_ROOT = os.path.join(REPO_ROOT, 'external_env', 'botzone-mahjong-environment')
MARKER = '>>>BOTZONE_REQUEST_KEEP_RUNNING<<<'
MASKED_VALUE = -1e38


def _set_cpu_threads():
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    with contextlib.suppress(Exception):
        torch.set_num_threads(1)


def _load_external_env(env_root):
    sys.path.insert(0, env_root)
    from mahjong_env.core import Mahjong
    from mahjong_env.utils import request2str, response2act
    return Mahjong, request2str, response2act


def _norm_response(response):
    parts = str(response).strip().split()
    if not parts:
        return 'PASS'
    head = parts[0].upper()
    if head == 'BUGANG':
        head = 'BUGANG'
    return ' '.join([head] + parts[1:])


class JsonOneShotBot:
    def __init__(self, name, bot_dir, timeout_sec=10.0, python='python'):
        self.name = name
        self.bot_dir = os.path.abspath(bot_dir)
        self.timeout_sec = timeout_sec
        self.python = python
        self.data = None

    def close(self):
        return None

    def _call(self, payload):
        if self.data is not None:
            payload['data'] = self.data
        proc_env = os.environ.copy()
        py_path = self.bot_dir
        parent = os.path.dirname(self.bot_dir)
        proc_env['PYTHONPATH'] = os.pathsep.join(
            [py_path, parent, proc_env.get('PYTHONPATH', '')]
        )
        completed = subprocess.run(
            [self.python, '__main__.py'],
            input=json.dumps(payload),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=self.bot_dir,
            env=proc_env,
            text=True,
            timeout=self.timeout_sec,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                '%s exited %s: %s' % (self.name, completed.returncode, completed.stderr[-1200:])
            )
        lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
        if not lines:
            raise RuntimeError('%s produced empty stdout' % self.name)
        try:
            output = json.loads(lines[-1])
        except json.JSONDecodeError as exc:
            raise RuntimeError('%s produced non-json stdout: %r' % (self.name, lines[-1])) from exc
        if 'data' in output:
            self.data = output['data']
        return _norm_response(output.get('response', 'PASS'))

    def start_game(self, game, seat):
        init0 = {
            'requests': ['0 %d %d' % (seat, game.round_wind)],
            'responses': [],
        }
        self._call(init0)
        init1 = {
            'requests': [
                '0 %d %d' % (seat, game.round_wind),
                '1 0 0 0 0 %s' % ' '.join(game.init_tiles[seat]),
            ],
            'responses': ['PASS'],
        }
        self._call(init1)

    def act(self, game, seat):
        payload = json.loads(game.request_json(seat))
        return self._call(payload)


class PersistentLineBot:
    def __init__(self, name, bot_dir, timeout_sec=15.0, python='python'):
        self.name = name
        self.bot_dir = os.path.abspath(bot_dir)
        self.timeout_sec = timeout_sec
        self.python = python
        self.proc = None

    def _ensure_started(self):
        if self.proc is not None:
            return
        proc_env = os.environ.copy()
        proc_env['PYTHONPATH'] = os.pathsep.join(
            [self.bot_dir, proc_env.get('PYTHONPATH', '')]
        )
        self.proc = subprocess.Popen(
            [self.python, '__main__.py'],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=self.bot_dir,
            env=proc_env,
            text=True,
            bufsize=1,
        )
        self.proc.stdin.write('1\n')
        self.proc.stdin.flush()

    def close(self):
        if self.proc is None:
            return
        if self.proc.poll() is None:
            self.proc.kill()
        try:
            self.proc.communicate(timeout=1)
        except Exception:
            pass
        self.proc = None

    def _ask_line(self, request_line):
        self._ensure_started()
        if self.proc.poll() is not None:
            stderr = self.proc.stderr.read() if self.proc.stderr else ''
            raise RuntimeError('%s exited early: %s' % (self.name, stderr[-1200:]))
        self.proc.stdin.write(request_line.strip() + '\n')
        self.proc.stdin.flush()
        deadline = time.time() + self.timeout_sec
        response = None
        while time.time() < deadline:
            line = self.proc.stdout.readline()
            if line == '':
                break
            line = line.strip()
            if not line:
                continue
            if line == MARKER:
                if response is None:
                    raise RuntimeError('%s emitted marker before response' % self.name)
                return _norm_response(response)
            response = line
        stderr = ''
        if self.proc.stderr:
            with contextlib.suppress(Exception):
                stderr = self.proc.stderr.read()
        raise RuntimeError('%s timed out/bad output on %r: %s' % (self.name, request_line, stderr[-1200:]))

    def start_game(self, game, seat):
        self._ask_line('0 %d %d' % (seat, game.round_wind))
        self._ask_line('1 0 0 0 0 %s' % ' '.join(game.init_tiles[seat]))

    def act(self, game, seat):
        request_line = game.request_simple(seat).splitlines()[-1]
        return self._ask_line(request_line)


class LocalPolicyBot:
    def __init__(
        self,
        name,
        policy_kind,
        checkpoint,
        width=None,
        blocks=None,
        dropout=0.08,
        no_planner=True,
    ):
        _set_cpu_threads()
        from feature import FeatureAgent
        from policy import Strategy, choose_action
        from rich_feature import build_rich_v1
        from rich_feature_v2 import build_rich_v2
        from supervised_rich_v1 import RichV1Policy
        from supervised_rich_v2 import RichV2Policy

        self.name = name
        self.policy_kind = policy_kind
        self.checkpoint = os.path.abspath(checkpoint)
        self.FeatureAgent = FeatureAgent
        self.Strategy = Strategy
        self.choose_action = choose_action
        self.build_rich_v1 = build_rich_v1
        self.build_rich_v2 = build_rich_v2
        self.no_planner = no_planner
        self.device = torch.device('cpu')

        if policy_kind == 'rich_v2':
            model = RichV2Policy(
                width=width or 256,
                blocks=blocks or 8,
                dropout=dropout,
            )
        elif policy_kind == 'rich':
            model = RichV1Policy(
                width=width or 128,
                blocks=blocks or 4,
                dropout=dropout,
            )
        else:
            raise ValueError('unsupported local policy kind %s' % policy_kind)
        state = torch.load(self.checkpoint, map_location='cpu')
        model.load_state_dict(state, strict=True)
        self.model = model.eval()
        self.agent = None
        self.angang = None
        self.zimo = False

    def close(self):
        return None

    def start_game(self, game, seat):
        self.agent = self.FeatureAgent(seat)
        self.agent.request2obs('Wind %s' % game.round_wind)
        self.agent.request2obs(' '.join(['Deal', *game.init_tiles[seat]]))
        self.angang = None
        self.zimo = False

    def _fallback_response(self, obs):
        mask = obs['action_mask']
        if len(mask) > 1 and mask[1] > 0:
            return 'Hu'
        if len(mask) > 0 and mask[0] > 0:
            return 'Pass'
        for action, value in enumerate(mask):
            if value > 0:
                return self.agent.action2response(action)
        return 'Pass'

    def _obs2response(self, obs):
        if obs is None:
            return 'Pass'
        mask = obs['action_mask']
        if not np.asarray(mask).any():
            return 'Pass'
        if self.policy_kind == 'rich_v2':
            rich_obs = self.build_rich_v2(obs.get('rich_state'))
        else:
            rich_obs = self.build_rich_v1(obs.get('rich_state'))
        with torch.no_grad():
            logits = self.model({
                'is_training': False,
                'obs': {
                    'observation': torch.from_numpy(np.expand_dims(rich_obs, 0)),
                    'action_mask': torch.from_numpy(np.expand_dims(mask, 0)),
                },
            }).detach().cpu().flatten()
        strategy = self.Strategy(
            force_hu=True,
            enable_planner_bias=not self.no_planner,
            enable_discard_efficiency_bias=not self.no_planner,
        )
        action = self.choose_action(logits, mask, strategy=strategy, observation=obs)
        return self.agent.action2response(action)

    def act(self, game, seat):
        request_line = game.request_simple(seat).splitlines()[-1]
        t = request_line.split()
        if not t:
            return 'PASS'
        if t[0] == '0':
            self.agent = self.FeatureAgent(int(t[1]))
            self.agent.request2obs('Wind %s' % t[2])
            return 'PASS'
        if t[0] == '1':
            self.agent.request2obs(' '.join(['Deal', *t[5:]]))
            return 'PASS'
        if t[0] == '2':
            obs = self.agent.request2obs('Draw %s' % t[1])
            response = self._obs2response(obs)
            parts = response.split()
            if parts[0] == 'Hu':
                return 'HU'
            if parts[0] == 'Play':
                return 'PLAY %s' % parts[1]
            if parts[0] == 'Gang':
                self.angang = parts[1]
                return 'GANG %s' % parts[1]
            if parts[0] == 'BuGang':
                return 'BUGANG %s' % parts[1]
            return _norm_response(response)
        if t[0] != '3':
            return 'PASS'

        p = int(t[1])
        if t[2] == 'DRAW':
            self.agent.request2obs('Player %d Draw' % p)
            self.zimo = True
            return 'PASS'
        if t[2] == 'GANG':
            if p == seat and self.angang:
                self.agent.request2obs('Player %d AnGang %s' % (p, self.angang))
            elif self.zimo:
                self.agent.request2obs('Player %d AnGang' % p)
            else:
                self.agent.request2obs('Player %d Gang' % p)
            return 'PASS'
        if t[2] == 'BUGANG':
            obs = self.agent.request2obs('Player %d BuGang %s' % (p, t[3]))
            if p == seat:
                return 'PASS'
            response = self._obs2response(obs)
            return 'HU' if response == 'Hu' else 'PASS'

        self.zimo = False
        if t[2] == 'CHI':
            self.agent.request2obs('Player %d Chi %s' % (p, t[3]))
        elif t[2] == 'PENG':
            self.agent.request2obs('Player %d Peng' % p)
        obs = self.agent.request2obs('Player %d Play %s' % (p, t[-1]))
        if p == seat:
            return 'PASS'
        response = self._obs2response(obs)
        parts = response.split()
        if parts[0] == 'Hu':
            return 'HU'
        if parts[0] == 'Pass':
            return 'PASS'
        if parts[0] == 'Gang':
            self.angang = None
            return 'GANG'
        if parts[0] in ('Peng', 'Chi'):
            obs = self.agent.request2obs('Player %d ' % seat + response)
            response2 = self._obs2response(obs)
            self.agent.request2obs('Player %d Un' % seat + response)
            return ' '.join([parts[0].upper(), *parts[1:], response2.split()[-1]])
        return _norm_response(response)


def _make_bot(spec):
    kind, name, path = spec.split(':', 2)
    if kind == 'json':
        return JsonOneShotBot(name, path)
    if kind == 'line':
        return PersistentLineBot(name, path)
    if kind == 'policy':
        parts = spec.split(':')
        if len(parts) < 4:
            raise ValueError('policy spec must be policy:name:kind:checkpoint[:width[:blocks[:planner]]]')
        _, policy_name, policy_kind, checkpoint = parts[:4]
        width = int(parts[4]) if len(parts) > 4 and parts[4] else None
        blocks = int(parts[5]) if len(parts) > 5 and parts[5] else None
        planner = parts[6] if len(parts) > 6 else 'no_planner'
        return LocalPolicyBot(
            policy_name,
            policy_kind,
            checkpoint,
            width=width,
            blocks=blocks,
            no_planner=(planner != 'planner'),
        )
    raise ValueError('unknown bot spec kind %s' % kind)


def _is_invalid_reward(rewards):
    values = sorted(rewards.values())
    return values == [-30, 10, 10, 10]


def evaluate(args):
    Mahjong, request2str, response2act = _load_external_env(args.env_root)
    random.seed(args.seed)
    totals = {
        'episodes': 0,
        'steps': 0,
        'terminal_games': 0,
        'invalid_games': 0,
        'my_reward_sum': 0.0,
        'external_reward_sum': 0.0,
        'my_positive': 0,
        'my_best': 0,
        'my_worst': 0,
    }
    start = time.time()
    last_rewards = None
    reusable_my_bot = _make_bot(args.my_bot) if args.reuse_my_bot else None
    try:
        for episode in range(args.episodes):
            my_seat = episode % 4 if args.rotate_seat else args.my_seat
            game = Mahjong(random_seed=args.seed + episode)
            with contextlib.redirect_stdout(io.StringIO()):
                game.init()

            bots = []
            episode_owned = []
            try:
                for seat in range(4):
                    if seat == my_seat and reusable_my_bot is not None:
                        bot = reusable_my_bot
                    else:
                        spec = args.my_bot if seat == my_seat else args.external_bot
                        bot = _make_bot(spec)
                        episode_owned.append(bot)
                    bot.start_game(game, seat)
                    bots.append(bot)

                steps = 0
                while not game.done and steps < args.max_steps:
                    actions = []
                    for seat, bot in enumerate(bots):
                        response = bot.act(game, seat)
                        actions.append(response2act(response, seat))
                    with contextlib.redirect_stdout(io.StringIO()):
                        game.step(actions)
                    steps += 1

                rewards = {int(k): float(v) for k, v in game.rewards.items()}
                last_rewards = rewards
                totals['episodes'] += 1
                totals['steps'] += steps
                if any(value != 0 for value in rewards.values()):
                    totals['terminal_games'] += 1
                if _is_invalid_reward(rewards):
                    totals['invalid_games'] += 1
                my_reward = rewards[my_seat]
                ext_rewards = [value for seat, value in rewards.items() if seat != my_seat]
                totals['my_reward_sum'] += my_reward
                totals['external_reward_sum'] += sum(ext_rewards) / len(ext_rewards)
                values = list(rewards.values())
                totals['my_positive'] += int(my_reward > 0)
                totals['my_best'] += int(my_reward == max(values))
                totals['my_worst'] += int(my_reward == min(values))
                if args.verbose:
                    print('episode=%d my_seat=%d steps=%d rewards=%s' % (episode, my_seat, steps, rewards))
            finally:
                for bot in episode_owned:
                    bot.close()
    finally:
        if reusable_my_bot is not None:
            reusable_my_bot.close()

    elapsed = time.time() - start
    episodes = max(1, totals['episodes'])
    steps = max(1, totals['steps'])
    summary = {
        'my_bot': args.my_bot,
        'external_bot': args.external_bot,
        'seed': args.seed,
        'episodes': totals['episodes'],
        'avg_steps': totals['steps'] / episodes,
        'my_avg_reward': totals['my_reward_sum'] / episodes,
        'external_avg_reward': totals['external_reward_sum'] / episodes,
        'reward_delta': (totals['my_reward_sum'] - totals['external_reward_sum']) / episodes,
        'my_positive_rate': totals['my_positive'] / episodes,
        'my_best_rate': totals['my_best'] / episodes,
        'my_worst_rate': totals['my_worst'] / episodes,
        'terminal_games': totals['terminal_games'],
        'invalid_games': totals['invalid_games'],
        'last_rewards': last_rewards,
        'duration_sec': round(elapsed, 3),
        'sec_per_step': round(elapsed / steps, 6),
    }
    if args.report_json:
        report_dir = os.path.dirname(args.report_json)
        if report_dir:
            os.makedirs(report_dir, exist_ok=True)
        with open(args.report_json, 'w') as f:
            json.dump(summary, f, indent=2, sort_keys=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description='CPU-only Botzone-process matchup against an external bot.')
    parser.add_argument('--env-root', default=DEFAULT_ENV_ROOT)
    parser.add_argument('--my-bot', required=True, help='line:name:/path, json:name:/path, or policy:name:kind:checkpoint[:width[:blocks[:planner]]]')
    parser.add_argument('--external-bot', required=True, help='json:name:/path or line:name:/path')
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--max-steps', type=int, default=512)
    parser.add_argument('--seed', type=int, default=20260622)
    parser.add_argument('--my-seat', type=int, default=0)
    parser.add_argument('--rotate-seat', action='store_true', default=True)
    parser.add_argument('--reuse-my-bot', action='store_true', default=True)
    parser.add_argument('--report-json', default='')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()
    summary = evaluate(args)
    for key in [
        'episodes', 'avg_steps', 'my_avg_reward', 'external_avg_reward', 'reward_delta',
        'my_positive_rate', 'my_best_rate', 'my_worst_rate', 'terminal_games',
        'invalid_games', 'duration_sec', 'sec_per_step',
    ]:
        print('%s: %s' % (key, summary[key]))


if __name__ == '__main__':
    main()
