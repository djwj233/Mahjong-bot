import itertools

import numpy as np


# Action layout copied from FeatureAgent:
# Pass1 + Hu1 + Play34 + Chi63 + Peng34 + Gang34 + AnGang34 + BuGang34
OFFSET_PASS = 0
OFFSET_HU = 1
OFFSET_PLAY = 2
OFFSET_CHI = 36
OFFSET_PENG = 99
OFFSET_GANG = 133
OFFSET_ANGANG = 167
OFFSET_BUGANG = 201
ACT_SIZE = 235

SUIT_PERMUTATIONS = tuple(itertools.permutations((0, 1, 2)))

# Channels whose row dimension means tile suit. Other channels may encode
# relative seat, wall count, or flags, so do not permute those rows blindly.
TILE_CHANNELS = np.array([
    2, 3, 4, 5,      # hand_count_1..4
    6, 7,            # packs
    8, 9,            # discards
    10, 11, 12, 13,  # visible_count_1..4
    14, 15,          # remaining_estimate, current_tile
], dtype=np.int64)


def _permute_tile_index(tile_index, perm):
    if tile_index < 0 or tile_index >= 34:
        return tile_index
    if tile_index >= 27:
        return tile_index
    suit, rank = divmod(tile_index, 9)
    return perm[suit] * 9 + rank


def permute_action(action, perm):
    action = int(action)
    if action < OFFSET_PLAY:
        return action
    if action < OFFSET_CHI:
        return OFFSET_PLAY + _permute_tile_index(action - OFFSET_PLAY, perm)
    if action < OFFSET_PENG:
        value = action - OFFSET_CHI
        suit, rest = divmod(value, 21)
        return OFFSET_CHI + perm[suit] * 21 + rest
    if action < OFFSET_GANG:
        return OFFSET_PENG + _permute_tile_index(action - OFFSET_PENG, perm)
    if action < OFFSET_ANGANG:
        return OFFSET_GANG + _permute_tile_index(action - OFFSET_GANG, perm)
    if action < OFFSET_BUGANG:
        return OFFSET_ANGANG + _permute_tile_index(action - OFFSET_ANGANG, perm)
    if action < ACT_SIZE:
        return OFFSET_BUGANG + _permute_tile_index(action - OFFSET_BUGANG, perm)
    return action


ACTION_PERMUTATIONS = []
for perm in SUIT_PERMUTATIONS:
    table = np.arange(ACT_SIZE, dtype=np.int64)
    for action in range(ACT_SIZE):
        table[action] = permute_action(action, perm)
    ACTION_PERMUTATIONS.append(table)
ACTION_PERMUTATIONS = tuple(ACTION_PERMUTATIONS)


def augment_suit_sample(obs, mask, action, rng=np.random):
    """Apply a legal W/T/B suit permutation to rich_v1 obs, mask and action."""
    perm_id = int(rng.randint(len(SUIT_PERMUTATIONS)))
    perm = SUIT_PERMUTATIONS[perm_id]
    if perm == (0, 1, 2):
        return obs, mask, action

    out_obs = obs.copy()
    out_obs[TILE_CHANNELS, :, :] = obs[TILE_CHANNELS, :, :]
    for old_suit, new_suit in enumerate(perm):
        out_obs[TILE_CHANNELS, new_suit, :] = obs[TILE_CHANNELS, old_suit, :]

    action_perm = ACTION_PERMUTATIONS[perm_id]
    out_mask = np.zeros_like(mask)
    legal = np.nonzero(mask)[0]
    out_mask[action_perm[legal]] = mask[legal]
    out_action = int(action_perm[int(action)])
    return out_obs, out_mask, out_action


def validate_action_permutations():
    for table in ACTION_PERMUTATIONS:
        if sorted(table.tolist()) != list(range(ACT_SIZE)):
            raise AssertionError('action permutation is not bijective')
        if table[OFFSET_PASS] != OFFSET_PASS or table[OFFSET_HU] != OFFSET_HU:
            raise AssertionError('pass/hu must stay fixed')

