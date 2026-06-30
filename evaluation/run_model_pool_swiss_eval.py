import argparse
import json
import os
import subprocess
import sys
import time


HERE = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, '..'))
LEGACY_ROOT = os.path.abspath(os.path.join(REPO_ROOT, '..'))


MODELS = {
    'rich_v2_teacher': {
        'kind': 'rich_v2',
        'checkpoint': os.path.join(REPO_ROOT, 'model/rich_v2_teacher.pt'),
        'width': 256,
        'blocks': 8,
        'no_planner': True,
    },
    'rich_v2_weighted_teacher': {
        'kind': 'rich_v2',
        'checkpoint': os.path.join(REPO_ROOT, 'model/checkpoint_rich_v2_weighted/stage3_clean_polish/best.pkl'),
        'width': 256,
        'blocks': 8,
        'no_planner': True,
    },
    'rich_v2_student_new': {
        'kind': 'rich',
        'checkpoint': os.path.join(REPO_ROOT, 'model/checkpoint_rich_v2_student_v5size/best_ema.pkl'),
        'width': 128,
        'blocks': 4,
        'no_planner': True,
    },
    'hybrid_student_old': {
        'kind': 'rich',
        'checkpoint': os.path.join(REPO_ROOT, 'model/checkpoint_hybrid_v1_student_v5size/best_ema.pkl'),
        'width': 128,
        'blocks': 4,
        'no_planner': True,
    },
    'v6_planner': {
        'kind': 'rich',
        'checkpoint': os.path.join(LEGACY_ROOT, 'v6_best.pkl'),
        'width': 256,
        'blocks': 8,
        'no_planner': False,
    },
    'v5_no_planner': {
        'kind': 'rich',
        'checkpoint': os.path.join(LEGACY_ROOT, 'v5_best.pkl'),
        'width': 128,
        'blocks': 4,
        'no_planner': True,
    },
}


ROUND1 = [
    ('rich_v2_teacher', 'v5_no_planner'),
    ('rich_v2_student_new', 'v6_planner'),
    ('rich_v2_weighted_teacher', 'hybrid_student_old'),
]


def _add_model_args(cmd, prefix, cfg):
    cmd.extend([
        '--%s-kind' % prefix,
        cfg['kind'],
        '--%s-checkpoint' % prefix,
        cfg['checkpoint'],
        '--%s-width' % prefix,
        str(cfg['width']),
        '--%s-blocks' % prefix,
        str(cfg['blocks']),
    ])
    if cfg.get('no_planner'):
        cmd.append('--%s-no-planner' % prefix)


def _match_path(output_dir, round_idx, match_idx, a, b):
    return os.path.join(output_dir, 'round%d_match%d_%s_vs_%s.json' % (round_idx, match_idx, a, b))


def run_round(pairs, round_idx, args):
    procs = []
    results = []
    for match_idx, (a, b) in enumerate(pairs, 1):
        out_path = _match_path(args.output_dir, round_idx, match_idx, a, b)
        cmd = [
            sys.executable,
            os.path.join(HERE, 'evaluate_any_matchup.py'),
            '--episodes',
            str(args.episodes),
            '--seed',
            str(args.seed + round_idx * 100 + match_idx),
            '--device',
            args.device,
            '--torch-threads',
            '1',
            '--report-json',
            out_path,
        ]
        _add_model_args(cmd, 'candidate', MODELS[a])
        _add_model_args(cmd, 'baseline', MODELS[b])
        env = os.environ.copy()
        if args.device.startswith('cuda'):
            env['CUDA_VISIBLE_DEVICES'] = str((match_idx - 1) % max(1, args.gpus))
        log_path = out_path + '.stdout'
        log_f = open(log_path, 'w')
        print('round%d match%d %s vs %s -> %s' % (round_idx, match_idx, a, b, out_path), flush=True)
        proc = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        procs.append((proc, log_f, out_path, a, b, cmd))

    for proc, log_f, out_path, a, b, cmd in procs:
        code = proc.wait()
        log_f.close()
        if code != 0:
            raise RuntimeError('match failed %s vs %s code=%s cmd=%s' % (a, b, code, ' '.join(cmd)))
        with open(out_path) as f:
            data = json.load(f)
        delta = float(data['reward_delta'])
        if delta > args.tie_margin:
            winner = a
            loser = b
            score_a, score_b = 1.0, 0.0
        elif delta < -args.tie_margin:
            winner = b
            loser = a
            score_a, score_b = 0.0, 1.0
        else:
            winner = 'draw'
            loser = 'draw'
            score_a = score_b = 0.5
        result = {
            'round': round_idx,
            'candidate': a,
            'baseline': b,
            'winner': winner,
            'loser': loser,
            'score_candidate': score_a,
            'score_baseline': score_b,
            'reward_delta': delta,
            'candidate_avg_reward': data['candidate_avg_reward'],
            'baseline_avg_reward': data['baseline_avg_reward'],
            'candidate_positive_rate': data['candidate_positive_rate'],
            'candidate_best_rate': data['candidate_best_rate'],
            'candidate_worst_rate': data['candidate_worst_rate'],
            'illegal_actions': data['illegal_actions'],
            'report_json': out_path,
        }
        results.append(result)
        print(
            'round%d %s vs %s delta=%+.4f winner=%s illegal=%s'
            % (round_idx, a, b, delta, winner, data['illegal_actions']),
            flush=True,
        )
    return results


def make_round2_pairings(standings, played):
    ordered = sorted(
        standings,
        key=lambda name: (-standings[name]['score'], -standings[name]['delta'], name),
    )
    pairs = []
    used = set()
    for name in ordered:
        if name in used:
            continue
        candidate = None
        for other in ordered:
            if other == name or other in used:
                continue
            if frozenset((name, other)) not in played:
                candidate = other
                break
        if candidate is None:
            for other in ordered:
                if other != name and other not in used:
                    candidate = other
                    break
        if candidate is None:
            break
        pairs.append((name, candidate))
        used.add(name)
        used.add(candidate)
    return pairs


def update_standings(standings, result):
    a = result['candidate']
    b = result['baseline']
    standings[a]['score'] += result['score_candidate']
    standings[b]['score'] += result['score_baseline']
    standings[a]['delta'] += result['reward_delta']
    standings[b]['delta'] -= result['reward_delta']
    standings[a]['games'] += 1
    standings[b]['games'] += 1


def main():
    parser = argparse.ArgumentParser(description='Two-round Swiss-like model pool evaluation.')
    parser.add_argument('--output-dir', default=os.path.join(REPO_ROOT, 'reports/pool_swiss_20260622'))
    parser.add_argument('--episodes', type=int, default=40)
    parser.add_argument('--seed', type=int, default=20260650)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--gpus', type=int, default=3)
    parser.add_argument('--tie-margin', type=float, default=0.05)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    missing = [name for name, cfg in MODELS.items() if not os.path.exists(cfg['checkpoint'])]
    if missing:
        raise RuntimeError('missing checkpoints for %s' % ', '.join(missing))

    standings = {
        name: {'score': 0.0, 'delta': 0.0, 'games': 0}
        for name in MODELS
    }
    played = set()
    all_results = []

    round1_results = run_round(ROUND1, 1, args)
    for result in round1_results:
        update_standings(standings, result)
        played.add(frozenset((result['candidate'], result['baseline'])))
    all_results.extend(round1_results)

    round2_pairs = make_round2_pairings(standings, played)
    round2_results = run_round(round2_pairs, 2, args)
    for result in round2_results:
        update_standings(standings, result)
        played.add(frozenset((result['candidate'], result['baseline'])))
    all_results.extend(round2_results)

    ranking = sorted(
        standings.items(),
        key=lambda item: (-item[1]['score'], -item[1]['delta'], item[0]),
    )
    summary = {
        'episodes_per_match': args.episodes,
        'seed': args.seed,
        'round1_pairs': ROUND1,
        'round2_pairs': round2_pairs,
        'results': all_results,
        'standings': standings,
        'ranking': [
            {'name': name, **values}
            for name, values in ranking
        ],
    }
    summary_path = os.path.join(args.output_dir, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print('summary: %s' % summary_path)
    for row in summary['ranking']:
        print(
            '%s score=%.1f delta=%+.4f games=%d'
            % (row['name'], row['score'], row['delta'], row['games'])
        )


if __name__ == '__main__':
    main()
