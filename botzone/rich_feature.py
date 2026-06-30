from collections import Counter

import numpy as np


RICH_V1_SCHEMA = 'rich_v1'
RICH_V1_CHANNELS = 24
RICH_V1_SHAPE = (RICH_V1_CHANNELS, 4, 9)

TILE_LIST = [
    *('W%d' % (i + 1) for i in range(9)),
    *('T%d' % (i + 1) for i in range(9)),
    *('B%d' % (i + 1) for i in range(9)),
    *('F%d' % (i + 1) for i in range(4)),
    *('J%d' % (i + 1) for i in range(3)),
]
OFFSET_TILE = {tile: idx for idx, tile in enumerate(TILE_LIST)}


CHANNELS = {
    'seat_wind': 0,
    'prevalent_wind': 1,
    'hand_count_1': 2,
    'hand_count_2': 3,
    'hand_count_3': 4,
    'hand_count_4': 5,
    'self_pack': 6,
    'opponent_pack': 7,
    'self_discard': 8,
    'opponent_discard': 9,
    'visible_count_1': 10,
    'visible_count_2': 11,
    'visible_count_3': 12,
    'visible_count_4': 13,
    'remaining_estimate': 14,
    'current_tile': 15,
    'tile_from': 16,
    'last_action_draw': 17,
    'last_action_play': 18,
    'last_action_call': 19,
    'wall_remaining_self': 20,
    'wall_remaining_next': 21,
    'relative_seat': 22,
    'flags': 23,
}


def tile_index(tile):
    return OFFSET_TILE.get(tile)


def tile_coord(tile):
    idx = tile_index(tile)
    if idx is None:
        return None
    return divmod(idx, 9)


def _mark_tile(tensor, channel, tile, value=1.0):
    coord = tile_coord(tile)
    if coord is None:
        return
    suit, rank = coord
    tensor[channel, suit, rank] = value


def _mark_count(tensor, channel_base, tile, count):
    coord = tile_coord(tile)
    if coord is None:
        return
    suit, rank = coord
    for i in range(min(4, int(count))):
        tensor[channel_base + i, suit, rank] = 1.0


def _pack_tiles(pack):
    if len(pack) < 2:
        return []
    pack_type, tile = pack[0], pack[1]
    if tile == 'CONCEALED':
        return []
    if pack_type == 'CHI' and tile and tile[0] in 'WTB':
        num = int(tile[1])
        return [tile[0] + str(num + offset) for offset in (-1, 0, 1)]
    if pack_type == 'PENG':
        return [tile] * 3
    if pack_type == 'GANG':
        return [tile] * 4
    return [tile]


def _last_action_type(last_request):
    if not last_request:
        return None
    parts = last_request.split()
    if len(parts) >= 3 and parts[2] == 'Draw':
        return 'draw'
    if len(parts) >= 3 and parts[2] == 'Play':
        return 'play'
    if len(parts) >= 3 and parts[2] in ('Chi', 'Peng', 'Gang', 'AnGang', 'BuGang'):
        return 'call'
    if parts[0] == 'Draw':
        return 'draw'
    return None


def build_rich_v1(rich_state):
    """Build a versioned rich_v1 tensor from FeatureAgent.rich_state.

    This is intentionally separate from legacy 6x4x9 features so old SL data
    cannot be silently mixed with rich_v1 training.
    """
    tensor = np.zeros(RICH_V1_SHAPE, dtype=np.float32)
    rich = rich_state or {}

    seat = rich.get('seat_wind')
    prevalent = rich.get('prevalent_wind')
    if seat is not None:
        _mark_tile(tensor, CHANNELS['seat_wind'], 'F%d' % (int(seat) + 1))
    if prevalent is not None:
        _mark_tile(tensor, CHANNELS['prevalent_wind'], 'F%d' % (int(prevalent) + 1))

    hand_counter = Counter(rich.get('hand', []))
    for tile, count in hand_counter.items():
        _mark_count(tensor, CHANNELS['hand_count_1'], tile, count)

    packs = rich.get('packs', []) or []
    for player_idx, player_packs in enumerate(packs):
        channel = CHANNELS['self_pack'] if player_idx == 0 else CHANNELS['opponent_pack']
        for pack in player_packs:
            for tile in _pack_tiles(pack):
                _mark_tile(tensor, channel, tile)

    history = rich.get('history', []) or []
    for player_idx, discards in enumerate(history):
        channel = CHANNELS['self_discard'] if player_idx == 0 else CHANNELS['opponent_discard']
        for tile in discards:
            _mark_tile(tensor, channel, tile)

    shown = Counter(rich.get('shown_tiles', {}) or {})
    shown.update(hand_counter)
    for tile, count in shown.items():
        _mark_count(tensor, CHANNELS['visible_count_1'], tile, count)
        coord = tile_coord(tile)
        if coord is not None:
            suit, rank = coord
            tensor[CHANNELS['remaining_estimate'], suit, rank] = max(0.0, 4.0 - float(count)) / 4.0

    cur_tile = rich.get('cur_tile')
    if cur_tile:
        _mark_tile(tensor, CHANNELS['current_tile'], cur_tile)

    tile_from = rich.get('tile_from')
    if tile_from is not None:
        tensor[CHANNELS['tile_from'], int(tile_from) % 4, :] = 1.0
        tensor[CHANNELS['relative_seat'], int(tile_from) % 4, :] = 1.0

    last_action = _last_action_type(rich.get('last_request'))
    if last_action == 'draw':
        tensor[CHANNELS['last_action_draw'], :, :] = 1.0
    elif last_action == 'play':
        tensor[CHANNELS['last_action_play'], :, :] = 1.0
    elif last_action == 'call':
        tensor[CHANNELS['last_action_call'], :, :] = 1.0

    tile_wall = list(rich.get('tile_wall', []) or [])
    if tile_wall:
        tensor[CHANNELS['wall_remaining_self'], :, :] = max(0.0, float(tile_wall[0])) / 21.0
        if len(tile_wall) > 1:
            tensor[CHANNELS['wall_remaining_next'], :, :] = max(0.0, float(tile_wall[1])) / 21.0

    if rich.get('wall_last'):
        tensor[CHANNELS['flags'], 0, :] = 1.0
    if rich.get('is_about_kong'):
        tensor[CHANNELS['flags'], 1, :] = 1.0
    return tensor
