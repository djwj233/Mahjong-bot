import argparse
import json
import os

import numpy as np

from feature import FeatureAgent
from rich_feature_v2 import RICH_V2_SCHEMA, build_rich_v2


def average_ranks(scores):
    scores = np.asarray(scores, dtype=np.float32)
    order = np.argsort(-scores)
    ranks = np.zeros(4, dtype=np.float32)
    start = 0
    while start < 4:
        end = start + 1
        while end < 4 and scores[order[end]] == scores[order[start]]:
            end += 1
        avg_rank = 1.0 + 0.5 * (start + end - 1)
        ranks[order[start:end]] = avg_rank
        start = end
    return ranks


def score_to_player_weights(scores, min_weight=0.75, max_weight=1.45):
    scores = np.asarray(scores, dtype=np.float32)
    ranks = average_ranks(scores)
    rank_weight = np.interp(ranks, [1.0, 2.0, 3.0, 4.0], [1.35, 1.12, 0.95, 0.78])
    centered = scores - scores.mean()
    scale = max(float(np.max(np.abs(centered))), 1.0)
    score_weight = 1.0 + 0.25 * centered / scale
    weights = 0.75 * rank_weight + 0.25 * score_weight
    weights = np.clip(weights, min_weight, max_weight).astype(np.float32)
    weights *= 4.0 / max(float(weights.sum()), 1e-6)
    return weights.astype(np.float32), ranks.astype(np.float32)


class MatchBuffer:
    def __init__(self):
        self.obs = [[] for _ in range(4)]
        self.actions = [[] for _ in range(4)]

    def append(self, player, obs, action):
        self.obs[player].append(obs)
        self.actions[player].append(action)

    def replace_last_action(self, player, action):
        self.actions[player].pop()
        self.actions[player].append(action)

    def filter_single_action(self):
        filtered_obs = [[] for _ in range(4)]
        filtered_actions = [[] for _ in range(4)]
        for player in range(4):
            for idx, obs in enumerate(self.obs[player]):
                if obs['action_mask'].sum() > 1:
                    filtered_obs[player].append(obs)
                    filtered_actions[player].append(self.actions[player][idx])
        self.obs = filtered_obs
        self.actions = filtered_actions

    def clear(self):
        for values in self.obs:
            values.clear()
        for values in self.actions:
            values.clear()

    def save(self, output_dir, match_id, compressed, scores=None, save_weights=False, min_weight=0.75, max_weight=1.45):
        assert [len(x) for x in self.obs] == [len(x) for x in self.actions], 'obs actions not matching'
        samples = [
            (player, obs, action)
            for player in range(4)
            for obs, action in zip(self.obs[player], self.actions[player])
        ]
        rich_obs = np.stack([build_rich_v2(obs.get('rich_state')).astype(np.float16) for _, obs, _ in samples])
        mask = np.stack([obs['action_mask'] for _, obs, _ in samples]).astype(np.int8)
        act = np.array([action for _, _, action in samples], dtype=np.int64)
        payload = {
            'rich_obs': rich_obs,
            'mask': mask,
            'act': act,
            'schema': np.array(RICH_V2_SCHEMA),
        }
        if save_weights:
            if scores is None:
                scores = [0, 0, 0, 0]
            scores = np.asarray(scores, dtype=np.int16)
            player_weight, player_rank = score_to_player_weights(scores, min_weight, max_weight)
            player = np.array([player for player, _, _ in samples], dtype=np.int8)
            payload.update({
                'player': player,
                'final_score': np.array([scores[p] for p in player], dtype=np.int16),
                'final_rank': np.array([player_rank[p] for p in player], dtype=np.float16),
                'sample_weight': np.array([player_weight[p] for p in player], dtype=np.float16),
            })
        save = np.savez_compressed if compressed else np.savez
        save(os.path.join(output_dir, '%d.npz' % match_id), **payload)
        return len(samples)


def preprocess(
    input_path,
    output_dir,
    max_matches=None,
    compressed=True,
    save_weights=False,
    min_weight=0.75,
    max_weight=1.45,
):
    os.makedirs(output_dir, exist_ok=True)
    counts = []
    match_id = -1
    agents = None
    buffer = MatchBuffer()
    cur_tile = None

    with open(input_path, encoding='UTF-8') as f:
        for line in f:
            t = line.split()
            if not t:
                continue
            if t[0] == 'Match':
                if max_matches is not None and match_id + 1 >= max_matches:
                    break
                agents = [FeatureAgent(i) for i in range(4)]
                buffer.clear()
                match_id += 1
                if match_id % 128 == 0:
                    print('Processing rich_v2 match %d %s...' % (match_id, t[1]))
                continue
            if agents is None:
                continue
            if t[0] == 'Wind':
                for agent in agents:
                    agent.request2obs(line)
            elif t[0] == 'Player':
                p = int(t[1])
                if t[2] == 'Deal':
                    agents[p].request2obs(' '.join(t[2:]))
                elif t[2] == 'Draw':
                    for i in range(4):
                        if i == p:
                            buffer.append(p, agents[p].request2obs(' '.join(t[2:])), 0)
                        else:
                            agents[i].request2obs(' '.join(t[:3]))
                elif t[2] == 'Play':
                    buffer.replace_last_action(p, agents[p].response2action(' '.join(t[2:])))
                    for i in range(4):
                        if i == p:
                            agents[p].request2obs(line)
                        else:
                            buffer.append(i, agents[i].request2obs(line), 0)
                    cur_tile = t[3]
                elif t[2] == 'Chi':
                    buffer.replace_last_action(p, agents[p].response2action('Chi %s %s' % (cur_tile, t[3])))
                    for i in range(4):
                        if i == p:
                            buffer.append(p, agents[p].request2obs('Player %d Chi %s' % (p, t[3])), 0)
                        else:
                            agents[i].request2obs('Player %d Chi %s' % (p, t[3]))
                elif t[2] == 'Peng':
                    buffer.replace_last_action(p, agents[p].response2action('Peng %s' % t[3]))
                    for i in range(4):
                        if i == p:
                            buffer.append(p, agents[p].request2obs('Player %d Peng %s' % (p, t[3])), 0)
                        else:
                            agents[i].request2obs('Player %d Peng %s' % (p, t[3]))
                elif t[2] == 'Gang':
                    buffer.replace_last_action(p, agents[p].response2action('Gang %s' % t[3]))
                    for i in range(4):
                        agents[i].request2obs('Player %d Gang %s' % (p, t[3]))
                elif t[2] == 'AnGang':
                    buffer.replace_last_action(p, agents[p].response2action('AnGang %s' % t[3]))
                    for i in range(4):
                        if i == p:
                            agents[p].request2obs('Player %d AnGang %s' % (p, t[3]))
                        else:
                            agents[i].request2obs('Player %d AnGang' % p)
                elif t[2] == 'BuGang':
                    buffer.replace_last_action(p, agents[p].response2action('BuGang %s' % t[3]))
                    for i in range(4):
                        if i == p:
                            agents[p].request2obs('Player %d BuGang %s' % (p, t[3]))
                        else:
                            buffer.append(i, agents[i].request2obs('Player %d BuGang %s' % (p, t[3])), 0)
                elif t[2] == 'Hu':
                    buffer.replace_last_action(p, agents[p].response2action('Hu'))

                if t[2] in ['Peng', 'Gang', 'Hu']:
                    for k in range(5, 15, 5):
                        if len(t) <= k:
                            break
                        p_ignore = int(t[k + 1])
                        ignored_action = t[k + 2]
                        if ignored_action == 'Chi':
                            action = agents[p_ignore].response2action('Chi %s %s' % (cur_tile, t[k + 3]))
                        elif ignored_action == 'Peng':
                            action = agents[p_ignore].response2action('Peng %s' % t[k + 3])
                        elif ignored_action == 'Gang':
                            action = agents[p_ignore].response2action('Gang %s' % t[k + 3])
                        elif ignored_action == 'Hu':
                            action = agents[p_ignore].response2action('Hu')
                        else:
                            continue
                        buffer.replace_last_action(p_ignore, action)
            elif t[0] == 'Score':
                buffer.filter_single_action()
                scores = [int(value) for value in t[1:5]]
                counts.append(buffer.save(
                    output_dir,
                    match_id,
                    compressed,
                    scores=scores,
                    save_weights=save_weights,
                    min_weight=min_weight,
                    max_weight=max_weight,
                ))
                buffer.clear()

    with open(os.path.join(output_dir, 'count.json'), 'w') as f:
        json.dump(counts, f)
    meta = {
        'schema': RICH_V2_SCHEMA,
        'matches': len(counts),
        'samples': int(sum(counts)),
        'source': input_path,
        'compressed': bool(compressed),
        'sample_weights': bool(save_weights),
        'weight_min': float(min_weight),
        'weight_max': float(max_weight),
    }
    with open(os.path.join(output_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print('rich_v2 matches:', meta['matches'])
    print('rich_v2 samples:', meta['samples'])
    print('output_dir:', output_dir)


def main():
    parser = argparse.ArgumentParser(description='Build rich_v2 supervised data from data.txt.')
    parser.add_argument('--input', default='data/data.txt')
    parser.add_argument('--output-dir', default='data_rich_v2')
    parser.add_argument('--max-matches', type=int, default=None)
    parser.add_argument('--uncompressed', action='store_true')
    parser.add_argument('--save-weights', action='store_true')
    parser.add_argument('--min-weight', type=float, default=0.75)
    parser.add_argument('--max-weight', type=float, default=1.45)
    args = parser.parse_args()
    preprocess(
        args.input,
        args.output_dir,
        args.max_matches,
        compressed=not args.uncompressed,
        save_weights=args.save_weights,
        min_weight=args.min_weight,
        max_weight=args.max_weight,
    )


if __name__ == '__main__':
    main()
