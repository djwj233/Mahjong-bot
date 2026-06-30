from collections import Counter

import numpy as np

from rich_feature import (
    RICH_V1_CHANNELS,
    TILE_LIST,
    build_rich_v1,
    tile_coord,
    _pack_tiles,
)


RICH_V2_SCHEMA = 'rich_v2'
RICH_V2_CHANNELS = 80
RICH_V2_SHAPE = (RICH_V2_CHANNELS, 4, 9)

EXTRA = {
    'hand_presence': 24,
    'hand_pair': 25,
    'hand_triplet': 26,
    'hand_quad': 27,
    'legal_play': 28,
    'legal_call_tile': 29,
    'legal_kong_tile': 30,
    'discard_left': 31,
    'discard_across': 32,
    'discard_right': 33,
    'pack_left': 34,
    'pack_across': 35,
    'pack_right': 36,
    'all_discard_count': 37,
    'all_pack_count': 38,
    'opponent_discarded': 39,
    'dead_tile': 40,
    'scarce_tile': 41,
    'live_tile': 42,
    'terminal_tile': 43,
    'honor_tile': 44,
    'hand_left_neighbor': 45,
    'hand_right_neighbor': 46,
    'hand_nearby_density': 47,
    'hand_suit_count': 48,
    'hand_unique_suit_count': 49,
    'hand_pair_suit_count': 50,
    'visible_suit_count': 51,
    'remaining_suit_count': 52,
    'wall_by_player': 53,
    'pack_count_by_player': 54,
    'discard_count_by_player': 55,
    'action_type_available': 56,
    'legal_action_count': 57,
    'hand_closed': 58,
    'genbutsu_count': 59,
    'candidate_nearby_density': 60,
    'hand_single': 61,
    'hand_two': 62,
    'all_opponent_genbutsu': 63,
    'self_draw_context': 64,
    'response_context': 65,
    'after_call_context': 66,
    'about_kong_context': 67,
    'wall_last_context': 68,
    'legal_hu_context': 69,
    'legal_pass_context': 70,
    'legal_play_context': 71,
    'legal_chi_context': 72,
    'legal_peng_context': 73,
    'legal_gang_context': 74,
    'legal_bugang_context': 75,
    'source_relative': 76,
    'hu_priority_after_discard': 77,
    'open_hand_context': 78,
    'wall_phase': 79,
}


def _mark_tile(tensor, channel, tile, value=1.0):
    coord = tile_coord(tile)
    if coord is None:
        return
    suit, rank = coord
    tensor[channel, suit, rank] = value


def _add_tile(tensor, channel, tile, value=1.0, cap=1.0):
    coord = tile_coord(tile)
    if coord is None:
        return
    suit, rank = coord
    tensor[channel, suit, rank] = min(cap, tensor[channel, suit, rank] + value)


def _tile_from_index(tile_index):
    if 0 <= int(tile_index) < len(TILE_LIST):
        return TILE_LIST[int(tile_index)]
    return None


def _has_action(valid, begin, end):
    for action in valid:
        if begin <= int(action) < end:
            return True
    return False


def _request_action_type(last_request):
    if not last_request:
        return None
    parts = last_request.split()
    if not parts:
        return None
    if parts[0] == 'Draw':
        return 'Draw'
    if len(parts) >= 3 and parts[0] == 'Player':
        return parts[2]
    return parts[0]


def _mark_static_tiles(tensor):
    for tile in TILE_LIST:
        coord = tile_coord(tile)
        if coord is None:
            continue
        suit, rank = coord
        if suit == 3:
            tensor[EXTRA['honor_tile'], suit, rank] = 1.0
        elif rank in (0, 8):
            tensor[EXTRA['terminal_tile'], suit, rank] = 1.0


def _mark_hand_shape(tensor, hand_counter):
    for tile, count in hand_counter.items():
        _mark_tile(tensor, EXTRA['hand_presence'], tile)
        if count == 1:
            _mark_tile(tensor, EXTRA['hand_single'], tile)
        if count == 2:
            _mark_tile(tensor, EXTRA['hand_two'], tile)
        if count >= 2:
            _mark_tile(tensor, EXTRA['hand_pair'], tile)
        if count >= 3:
            _mark_tile(tensor, EXTRA['hand_triplet'], tile)
        if count >= 4:
            _mark_tile(tensor, EXTRA['hand_quad'], tile)

    for tile in TILE_LIST[:27]:
        suit, rank = divmod(TILE_LIST.index(tile), 9)
        count = hand_counter.get(tile, 0)
        if count <= 0:
            continue
        left = 0
        right = 0
        nearby = 0
        if rank - 1 >= 0:
            left = hand_counter.get(TILE_LIST[suit * 9 + rank - 1], 0)
            nearby += min(2, left)
        if rank + 1 < 9:
            right = hand_counter.get(TILE_LIST[suit * 9 + rank + 1], 0)
            nearby += min(2, right)
        if rank - 2 >= 0:
            nearby += min(1, hand_counter.get(TILE_LIST[suit * 9 + rank - 2], 0))
        if rank + 2 < 9:
            nearby += min(1, hand_counter.get(TILE_LIST[suit * 9 + rank + 2], 0))
        if left:
            _mark_tile(tensor, EXTRA['hand_left_neighbor'], tile)
        if right:
            _mark_tile(tensor, EXTRA['hand_right_neighbor'], tile)
        _mark_tile(tensor, EXTRA['hand_nearby_density'], tile, min(1.0, nearby / 6.0))

    for tile_idx, tile in enumerate(TILE_LIST[:27]):
        suit, rank = divmod(tile_idx, 9)
        nearby = 0
        if rank - 1 >= 0:
            nearby += min(2, hand_counter.get(TILE_LIST[suit * 9 + rank - 1], 0))
        if rank + 1 < 9:
            nearby += min(2, hand_counter.get(TILE_LIST[suit * 9 + rank + 1], 0))
        if rank - 2 >= 0:
            nearby += min(1, hand_counter.get(TILE_LIST[suit * 9 + rank - 2], 0))
        if rank + 2 < 9:
            nearby += min(1, hand_counter.get(TILE_LIST[suit * 9 + rank + 2], 0))
        if nearby:
            _mark_tile(tensor, EXTRA['candidate_nearby_density'], tile, min(1.0, nearby / 6.0))


def _mark_suit_summaries(tensor, rich, hand_counter):
    shown = Counter(rich.get('shown_tiles', {}) or {})
    shown.update(hand_counter)
    hand_count = [0, 0, 0, 0]
    hand_unique = [0, 0, 0, 0]
    hand_pairs = [0, 0, 0, 0]
    visible_count = [0, 0, 0, 0]
    remaining_count = [0, 0, 0, 0]
    tile_count_by_suit = [9, 9, 9, 7]

    for tile in TILE_LIST:
        coord = tile_coord(tile)
        if coord is None:
            continue
        suit, _rank = coord
        count = int(hand_counter.get(tile, 0))
        hand_count[suit] += count
        hand_unique[suit] += int(count > 0)
        hand_pairs[suit] += int(count >= 2)
        shown_count = int(shown.get(tile, 0))
        visible_count[suit] += shown_count
        remaining_count[suit] += max(0, 4 - shown_count)

    for suit in range(4):
        tensor[EXTRA['hand_suit_count'], suit, :] = min(1.0, hand_count[suit] / 14.0)
        tensor[EXTRA['hand_unique_suit_count'], suit, :] = min(1.0, hand_unique[suit] / float(tile_count_by_suit[suit]))
        tensor[EXTRA['hand_pair_suit_count'], suit, :] = min(1.0, hand_pairs[suit] / float(tile_count_by_suit[suit]))
        tensor[EXTRA['visible_suit_count'], suit, :] = min(1.0, visible_count[suit] / float(tile_count_by_suit[suit] * 4))
        tensor[EXTRA['remaining_suit_count'], suit, :] = min(1.0, remaining_count[suit] / float(tile_count_by_suit[suit] * 4))


def _mark_legal_actions(tensor, rich):
    valid = rich.get('valid_actions', []) or []
    cur_tile = rich.get('cur_tile')
    tensor[EXTRA['legal_action_count'], :, :] = min(1.0, len(valid) / 24.0)
    for action in valid:
        action = int(action)
        if action == 0:
            tensor[EXTRA['action_type_available'], 0, 0] = 1.0
        elif action == 1:
            tensor[EXTRA['action_type_available'], 0, 1] = 1.0
        if 2 <= action < 36:
            tensor[EXTRA['action_type_available'], 0, 2] = 1.0
            tile = _tile_from_index(action - 2)
            if tile:
                _mark_tile(tensor, EXTRA['legal_play'], tile)
        elif 36 <= action < 99:
            tensor[EXTRA['action_type_available'], 0, 3] = 1.0
            if cur_tile:
                _mark_tile(tensor, EXTRA['legal_call_tile'], cur_tile)
        elif 99 <= action < 133:
            tensor[EXTRA['action_type_available'], 0, 4] = 1.0
            tile = _tile_from_index(action - 99)
            if tile:
                _mark_tile(tensor, EXTRA['legal_call_tile'], tile)
        elif 133 <= action < 167:
            tensor[EXTRA['action_type_available'], 0, 5] = 1.0
            tile = _tile_from_index(action - 133)
            if tile:
                _mark_tile(tensor, EXTRA['legal_call_tile'], tile)
                _mark_tile(tensor, EXTRA['legal_kong_tile'], tile)
        elif 167 <= action < 201:
            tensor[EXTRA['action_type_available'], 0, 6] = 1.0
            tile = _tile_from_index(action - 167)
            if tile:
                _mark_tile(tensor, EXTRA['legal_kong_tile'], tile)
        elif 201 <= action < 235:
            tensor[EXTRA['action_type_available'], 0, 7] = 1.0
            tile = _tile_from_index(action - 201)
            if tile:
                _mark_tile(tensor, EXTRA['legal_kong_tile'], tile)


def _mark_opponents(tensor, rich):
    history = rich.get('history', []) or []
    history_sets = [set(x) for x in history]
    discard_channels = {
        1: EXTRA['discard_left'],
        2: EXTRA['discard_across'],
        3: EXTRA['discard_right'],
    }
    for player_idx in range(1, min(4, len(history))):
        for tile in history[player_idx]:
            _mark_tile(tensor, discard_channels[player_idx], tile)
            _add_tile(tensor, EXTRA['all_discard_count'], tile, value=0.25, cap=1.0)
            _mark_tile(tensor, EXTRA['opponent_discarded'], tile)
    if history:
        for tile in history[0]:
            _add_tile(tensor, EXTRA['all_discard_count'], tile, value=0.25, cap=1.0)

    packs = rich.get('packs', []) or []
    pack_channels = {
        1: EXTRA['pack_left'],
        2: EXTRA['pack_across'],
        3: EXTRA['pack_right'],
    }
    for player_idx in range(1, min(4, len(packs))):
        for pack in packs[player_idx]:
            for tile in _pack_tiles(pack):
                _mark_tile(tensor, pack_channels[player_idx], tile)
                _add_tile(tensor, EXTRA['all_pack_count'], tile, value=0.25, cap=1.0)
    if packs:
        for pack in packs[0]:
            for tile in _pack_tiles(pack):
                _add_tile(tensor, EXTRA['all_pack_count'], tile, value=0.25, cap=1.0)

    for tile in TILE_LIST:
        opponent_count = 0
        for player_idx in range(1, min(4, len(history))):
            opponent_count += int(tile in history_sets[player_idx])
        if opponent_count:
            _mark_tile(tensor, EXTRA['genbutsu_count'], tile, opponent_count / 3.0)
        if opponent_count == 3:
            _mark_tile(tensor, EXTRA['all_opponent_genbutsu'], tile)


def _mark_table_scalars(tensor, rich):
    tile_wall = list(rich.get('tile_wall', []) or [])
    for player_idx in range(min(4, len(tile_wall))):
        tensor[EXTRA['wall_by_player'], player_idx, :] = min(1.0, max(0.0, float(tile_wall[player_idx])) / 21.0)

    packs = rich.get('packs', []) or []
    for player_idx in range(min(4, len(packs))):
        tensor[EXTRA['pack_count_by_player'], player_idx, :] = min(1.0, len(packs[player_idx]) / 4.0)

    history = rich.get('history', []) or []
    for player_idx in range(min(4, len(history))):
        tensor[EXTRA['discard_count_by_player'], player_idx, :] = min(1.0, len(history[player_idx]) / 30.0)

    if not packs or len(packs[0]) == 0:
        tensor[EXTRA['hand_closed'], :, :] = 1.0


def _mark_rule_context(tensor, rich):
    valid = [int(x) for x in (rich.get('valid_actions', []) or [])]
    action_type = _request_action_type(rich.get('last_request'))
    tile_from = rich.get('tile_from')

    legal_hu = 1 in valid
    legal_pass = 0 in valid
    legal_play = _has_action(valid, 2, 36)
    legal_chi = _has_action(valid, 36, 99)
    legal_peng = _has_action(valid, 99, 133)
    legal_gang = _has_action(valid, 133, 201)
    legal_bugang = _has_action(valid, 201, 235)

    self_draw = action_type == 'Draw' or (tile_from == 0 and legal_play)
    response = tile_from is not None and int(tile_from) != 0 and (legal_pass or legal_hu or legal_peng or legal_chi or legal_gang)
    after_call = action_type in ('Chi', 'Peng') and legal_play
    about_kong = bool(rich.get('is_about_kong')) or action_type == 'BuGang'
    wall_last = bool(rich.get('wall_last'))
    open_hand = bool(rich.get('packs') and len(rich.get('packs')[0]) > 0)

    if self_draw:
        tensor[EXTRA['self_draw_context'], :, :] = 1.0
    if response:
        tensor[EXTRA['response_context'], :, :] = 1.0
    if after_call:
        tensor[EXTRA['after_call_context'], :, :] = 1.0
    if about_kong:
        tensor[EXTRA['about_kong_context'], :, :] = 1.0
    if wall_last:
        tensor[EXTRA['wall_last_context'], :, :] = 1.0
    if legal_hu:
        tensor[EXTRA['legal_hu_context'], :, :] = 1.0
    if legal_pass:
        tensor[EXTRA['legal_pass_context'], :, :] = 1.0
    if legal_play:
        tensor[EXTRA['legal_play_context'], :, :] = 1.0
    if legal_chi:
        tensor[EXTRA['legal_chi_context'], :, :] = 1.0
    if legal_peng:
        tensor[EXTRA['legal_peng_context'], :, :] = 1.0
    if legal_gang:
        tensor[EXTRA['legal_gang_context'], :, :] = 1.0
    if legal_bugang:
        tensor[EXTRA['legal_bugang_context'], :, :] = 1.0
    if open_hand:
        tensor[EXTRA['open_hand_context'], :, :] = 1.0

    if tile_from is not None:
        source = int(tile_from) % 4
        tensor[EXTRA['source_relative'], source, :] = 1.0
        if source != 0:
            # In multi-Hu, the nearer player after the discarder wins priority.
            # From self perspective: source=3 means highest priority, source=1 lowest.
            order_after_discarder = (4 - source) % 4
            if order_after_discarder:
                tensor[EXTRA['hu_priority_after_discard'], :, :] = (4.0 - float(order_after_discarder)) / 3.0

    tile_wall = list(rich.get('tile_wall', []) or [])
    total_wall = float(sum(max(0, int(x)) for x in tile_wall)) if tile_wall else 0.0
    ratio = total_wall / 84.0 if total_wall > 0 else 0.0
    if ratio > 0.66:
        tensor[EXTRA['wall_phase'], 0, :] = 1.0
    elif ratio > 0.33:
        tensor[EXTRA['wall_phase'], 1, :] = 1.0
    elif ratio > 0.0:
        tensor[EXTRA['wall_phase'], 2, :] = 1.0
    else:
        tensor[EXTRA['wall_phase'], 3, :] = 1.0


def _mark_availability(tensor, rich, hand_counter):
    shown = Counter(rich.get('shown_tiles', {}) or {})
    shown.update(hand_counter)
    for tile in TILE_LIST:
        count = int(shown.get(tile, 0))
        remaining = max(0, 4 - count)
        if remaining <= 0:
            _mark_tile(tensor, EXTRA['dead_tile'], tile)
        elif remaining <= 1:
            _mark_tile(tensor, EXTRA['scarce_tile'], tile)
        if remaining > 0:
            _mark_tile(tensor, EXTRA['live_tile'], tile, remaining / 4.0)


def build_rich_v2(rich_state):
    """Build rich_v2 by preserving rich_v1 as a prefix and adding derived maps."""
    tensor = np.zeros(RICH_V2_SHAPE, dtype=np.float32)
    tensor[:RICH_V1_CHANNELS] = build_rich_v1(rich_state)
    rich = rich_state or {}
    hand_counter = Counter(rich.get('hand', []))

    _mark_static_tiles(tensor)
    _mark_hand_shape(tensor, hand_counter)
    _mark_suit_summaries(tensor, rich, hand_counter)
    _mark_legal_actions(tensor, rich)
    _mark_opponents(tensor, rich)
    _mark_table_scalars(tensor, rich)
    _mark_rule_context(tensor, rich)
    _mark_availability(tensor, rich, hand_counter)
    return tensor
