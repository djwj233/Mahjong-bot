import numpy as np

from rich_augment import ACTION_PERMUTATIONS, SUIT_PERMUTATIONS


# rich_v2 keeps rich_v1 as channels 0..23. Listed extra channels have tile/suit
# row semantics and must be permuted together with W/T/B.
TILE_CHANNELS_V2 = np.array([
    2, 3, 4, 5,
    6, 7,
    8, 9,
    10, 11, 12, 13,
    14, 15,
    24, 25, 26, 27,
    28, 29, 30,
    31, 32, 33,
    34, 35, 36,
    37, 38, 39,
    40, 41, 42,
    43, 44,
    45, 46, 47,
    48, 49, 50,
    51, 52,
    59, 60, 61, 62, 63,
], dtype=np.int64)


def augment_suit_sample_v2(obs, mask, action, rng=np.random):
    perm_id = int(rng.randint(len(SUIT_PERMUTATIONS)))
    perm = SUIT_PERMUTATIONS[perm_id]
    if perm == (0, 1, 2):
        return obs, mask, action

    out_obs = obs.copy()
    out_obs[TILE_CHANNELS_V2, :, :] = obs[TILE_CHANNELS_V2, :, :]
    for old_suit, new_suit in enumerate(perm):
        out_obs[TILE_CHANNELS_V2, new_suit, :] = obs[TILE_CHANNELS_V2, old_suit, :]

    action_perm = ACTION_PERMUTATIONS[perm_id]
    out_mask = np.zeros_like(mask)
    legal = np.nonzero(mask)[0]
    out_mask[action_perm[legal]] = mask[legal]
    out_action = int(action_perm[int(action)])
    return out_obs, out_mask, out_action
