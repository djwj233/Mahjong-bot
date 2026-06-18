from agent import MahjongGBAgent
from collections import defaultdict
from collections import Counter
import numpy as np

try:
    from MahjongGB import MahjongFanCalculator
except:
    print('MahjongGB library required! Please visit https://github.com/ailab-pku/PyMahjongGB for more information.')
    raise

class FeatureAgent(MahjongGBAgent):
    
    '''
    observation: 6*4*9
        (men+quan+hand4)*4*9
    action_mask: 235
        pass1+hu1+discard34+chi63(3*7*3)+peng34+gang34+angang34+bugang34
    '''
    
    OBS_SIZE = 6
    ACT_SIZE = 235
    RICH_SCHEMA_VERSION = 'legacy6_rich_state_v1'
    observation_space = (OBS_SIZE, 4, 9)
    action_space = ACT_SIZE
    
    OFFSET_OBS = {
        'SEAT_WIND' : 0,
        'PREVALENT_WIND' : 1,
        'HAND' : 2
    }
    OFFSET_ACT = {
        'Pass' : 0,
        'Hu' : 1,
        'Play' : 2,
        'Chi' : 36,
        'Peng' : 99,
        'Gang' : 133,
        'AnGang' : 167,
        'BuGang' : 201
    }
    TILE_LIST = [
        *('W%d'%(i+1) for i in range(9)),
        *('T%d'%(i+1) for i in range(9)),
        *('B%d'%(i+1) for i in range(9)),
        *('F%d'%(i+1) for i in range(4)),
        *('J%d'%(i+1) for i in range(3))
    ]
    OFFSET_TILE = {c : i for i, c in enumerate(TILE_LIST)}
    
    def __init__(self, seatWind):
        self.seatWind = seatWind
        self.packs = [[] for i in range(4)]
        self.history = [[] for i in range(4)]
        self.tileWall = [21] * 4
        self.shownTiles = defaultdict(int)
        self.wallLast = False
        self.isAboutKong = False
        self.curTile = None
        self.tileFrom = None
        self.lastRequest = None
        self.obs = np.zeros((self.OBS_SIZE, 36))
        self.obs[self.OFFSET_OBS['SEAT_WIND']][self.OFFSET_TILE['F%d' % (self.seatWind + 1)]] = 1
    
    '''
    Wind 0..3
    Deal XX XX ...
    Player N Draw
    Player N Gang
    Player N(me) AnGang XX
    Player N(me) Play XX
    Player N(me) BuGang XX
    Player N(not me) Peng
    Player N(not me) Chi XX
    Player N(not me) AnGang
    
    Player N Hu
    Huang
    Player N Invalid
    Draw XX
    Player N(not me) Play XX
    Player N(not me) BuGang XX
    Player N(me) Peng
    Player N(me) Chi XX
    '''
    def request2obs(self, request):
        self.lastRequest = request
        t = request.split()
        if t[0] == 'Wind':
            self.prevalentWind = int(t[1])
            self.obs[self.OFFSET_OBS['PREVALENT_WIND']][self.OFFSET_TILE['F%d' % (self.prevalentWind + 1)]] = 1
            return
        if t[0] == 'Deal':
            self.hand = t[1:]
            self._hand_embedding_update()
            return
        if t[0] == 'Huang':
            self.valid = []
            return self._obs()
        if t[0] == 'Draw':
            # Available: Hu, Play, AnGang, BuGang
            self.tileWall[0] -= 1
            self.wallLast = self.tileWall[1] == 0
            tile = t[1]
            self.curTile = tile
            self.tileFrom = 0
            self.valid = []
            if self._check_mahjong(tile, isSelfDrawn = True, isAboutKong = self.isAboutKong):
                self.valid.append(self.OFFSET_ACT['Hu'])
            self.isAboutKong = False
            self.hand.append(tile)
            self._hand_embedding_update()
            for tile in set(self.hand):
                self.valid.append(self.OFFSET_ACT['Play'] + self.OFFSET_TILE[tile])
                if self.hand.count(tile) == 4 and not self.wallLast and self.tileWall[0] > 0:
                    self.valid.append(self.OFFSET_ACT['AnGang'] + self.OFFSET_TILE[tile])
            if not self.wallLast and self.tileWall[0] > 0:
                for packType, tile, offer in self.packs[0]:
                    if packType == 'PENG' and tile in self.hand:
                        self.valid.append(self.OFFSET_ACT['BuGang'] + self.OFFSET_TILE[tile])
            return self._obs()
        # Player N Invalid/Hu/Draw/Play/Chi/Peng/Gang/AnGang/BuGang XX
        p = (int(t[1]) + 4 - self.seatWind) % 4
        if t[2] == 'Draw':
            self.tileWall[p] -= 1
            self.wallLast = self.tileWall[(p + 1) % 4] == 0
            return
        if t[2] == 'Invalid':
            self.valid = []
            return self._obs()
        if t[2] == 'Hu':
            self.valid = []
            return self._obs()
        if t[2] == 'Play':
            self.tileFrom = p
            self.curTile = t[3]
            self.shownTiles[self.curTile] += 1
            self.history[p].append(self.curTile)
            if p == 0:
                self.hand.remove(self.curTile)
                self._hand_embedding_update()
                return
            else:
                # Available: Hu/Gang/Peng/Chi/Pass
                self.valid = []
                if self._check_mahjong(self.curTile):
                    self.valid.append(self.OFFSET_ACT['Hu'])
                if not self.wallLast:
                    if self.hand.count(self.curTile) >= 2:
                        self.valid.append(self.OFFSET_ACT['Peng'] + self.OFFSET_TILE[self.curTile])
                        if self.hand.count(self.curTile) == 3 and self.tileWall[0]:
                            self.valid.append(self.OFFSET_ACT['Gang'] + self.OFFSET_TILE[self.curTile])
                    color = self.curTile[0]
                    if p == 3 and color in 'WTB':
                        num = int(self.curTile[1])
                        tmp = []
                        for i in range(-2, 3): tmp.append(color + str(num + i))
                        if tmp[0] in self.hand and tmp[1] in self.hand:
                            self.valid.append(self.OFFSET_ACT['Chi'] + 'WTB'.index(color) * 21 + (num - 3) * 3 + 2)
                        if tmp[1] in self.hand and tmp[3] in self.hand:
                            self.valid.append(self.OFFSET_ACT['Chi'] + 'WTB'.index(color) * 21 + (num - 2) * 3 + 1)
                        if tmp[3] in self.hand and tmp[4] in self.hand:
                            self.valid.append(self.OFFSET_ACT['Chi'] + 'WTB'.index(color) * 21 + (num - 1) * 3)
                self.valid.append(self.OFFSET_ACT['Pass'])
                return self._obs()
        if t[2] == 'Chi':
            tile = t[3]
            color = tile[0]
            num = int(tile[1])
            self.packs[p].append(('CHI', tile, int(self.curTile[1]) - num + 2))
            self.shownTiles[self.curTile] -= 1
            for i in range(-1, 2):
                self.shownTiles[color + str(num + i)] += 1
            self.wallLast = self.tileWall[(p + 1) % 4] == 0
            if p == 0:
                # Available: Play
                self.valid = []
                self.hand.append(self.curTile)
                for i in range(-1, 2):
                    self.hand.remove(color + str(num + i))
                self._hand_embedding_update()
                for tile in set(self.hand):
                    self.valid.append(self.OFFSET_ACT['Play'] + self.OFFSET_TILE[tile])
                return self._obs()
            else:
                return
        if t[2] == 'UnChi':
            tile = t[3]
            color = tile[0]
            num = int(tile[1])
            self.packs[p].pop()
            self.shownTiles[self.curTile] += 1
            for i in range(-1, 2):
                self.shownTiles[color + str(num + i)] -= 1
            if p == 0:
                for i in range(-1, 2):
                    self.hand.append(color + str(num + i))
                self.hand.remove(self.curTile)
                self._hand_embedding_update()
            return
        if t[2] == 'Peng':
            self.packs[p].append(('PENG', self.curTile, (4 + p - self.tileFrom) % 4))
            self.shownTiles[self.curTile] += 2
            self.wallLast = self.tileWall[(p + 1) % 4] == 0
            if p == 0:
                # Available: Play
                self.valid = []
                for i in range(2):
                    self.hand.remove(self.curTile)
                self._hand_embedding_update()
                for tile in set(self.hand):
                    self.valid.append(self.OFFSET_ACT['Play'] + self.OFFSET_TILE[tile])
                return self._obs()
            else:
                return
        if t[2] == 'UnPeng':
            self.packs[p].pop()
            self.shownTiles[self.curTile] -= 2
            if p == 0:
                for i in range(2):
                    self.hand.append(self.curTile)
                self._hand_embedding_update()
            return
        if t[2] == 'Gang':
            self.packs[p].append(('GANG', self.curTile, (4 + p - self.tileFrom) % 4))
            self.shownTiles[self.curTile] += 3
            if p == 0:
                for i in range(3):
                    self.hand.remove(self.curTile)
                self._hand_embedding_update()
                self.isAboutKong = True
            return
        if t[2] == 'AnGang':
            tile = 'CONCEALED' if p else t[3]
            self.packs[p].append(('GANG', tile, 0))
            if p == 0:
                self.isAboutKong = True
                for i in range(4):
                    self.hand.remove(tile)
            else:
                self.isAboutKong = False
            return
        if t[2] == 'BuGang':
            tile = t[3]
            for i in range(len(self.packs[p])):
                if tile == self.packs[p][i][1]:
                    self.packs[p][i] = ('GANG', tile, self.packs[p][i][2])
                    break
            self.shownTiles[tile] += 1
            if p == 0:
                self.hand.remove(tile)
                self._hand_embedding_update()
                self.isAboutKong = True
                return
            else:
                # Available: Hu/Pass
                self.valid = []
                if self._check_mahjong(tile, isSelfDrawn = False, isAboutKong = True):
                    self.valid.append(self.OFFSET_ACT['Hu'])
                self.valid.append(self.OFFSET_ACT['Pass'])
                return self._obs()
        raise NotImplementedError('Unknown request %s!' % request)
    
    '''
    Pass
    Hu
    Play XX
    Chi XX
    Peng9
    Gang
    (An)Gang XX
    BuGang XX
    '''
    def action2response(self, action):
        if action < self.OFFSET_ACT['Hu']:
            return 'Pass'
        if action < self.OFFSET_ACT['Play']:
            return 'Hu'
        if action < self.OFFSET_ACT['Chi']:
            return 'Play ' + self.TILE_LIST[action - self.OFFSET_ACT['Play']]
        if action < self.OFFSET_ACT['Peng']:
            t = (action - self.OFFSET_ACT['Chi']) // 3
            return 'Chi ' + 'WTB'[t // 7] + str(t % 7 + 2)
        if action < self.OFFSET_ACT['Gang']:
            return 'Peng'
        if action < self.OFFSET_ACT['AnGang']:
            return 'Gang'
        if action < self.OFFSET_ACT['BuGang']:
            return 'Gang ' + self.TILE_LIST[action - self.OFFSET_ACT['AnGang']]
        return 'BuGang ' + self.TILE_LIST[action - self.OFFSET_ACT['BuGang']]
    
    '''
    Pass
    Hu
    Play XX
    Chi XX
    Peng
    Gang
    (An)Gang XX
    BuGang XX
    '''
    def response2action(self, response):
        t = response.split()
        if t[0] == 'Pass': return self.OFFSET_ACT['Pass']
        if t[0] == 'Hu': return self.OFFSET_ACT['Hu']
        if t[0] == 'Play': return self.OFFSET_ACT['Play'] + self.OFFSET_TILE[t[1]]
        if t[0] == 'Chi': return self.OFFSET_ACT['Chi'] + 'WTB'.index(t[1][0]) * 7 * 3 + (int(t[2][1]) - 2) * 3 + int(t[1][1]) - int(t[2][1]) + 1
        if t[0] == 'Peng': return self.OFFSET_ACT['Peng'] + self.OFFSET_TILE[t[1]]
        if t[0] == 'Gang': return self.OFFSET_ACT['Gang'] + self.OFFSET_TILE[t[1]]
        if t[0] == 'AnGang': return self.OFFSET_ACT['AnGang'] + self.OFFSET_TILE[t[1]]
        if t[0] == 'BuGang': return self.OFFSET_ACT['BuGang'] + self.OFFSET_TILE[t[1]]
        return self.OFFSET_ACT['Pass']
    
    def _obs(self):
        mask = np.zeros(self.ACT_SIZE)
        for a in self.valid:
            mask[a] = 1
        return {
            'observation': self.obs.reshape((self.OBS_SIZE, 4, 9)).copy(),
            'action_mask': mask,
            'rich_state': self._rich_state()
        }

    def _rich_state(self):
        return {
            'schema_version': self.RICH_SCHEMA_VERSION,
            'seat_wind': self.seatWind,
            'prevalent_wind': getattr(self, 'prevalentWind', None),
            'hand': list(getattr(self, 'hand', [])),
            'packs': [list(x) for x in self.packs],
            'history': [list(x) for x in self.history],
            'tile_wall': list(self.tileWall),
            'shown_tiles': dict(self.shownTiles),
            'wall_last': self.wallLast,
            'is_about_kong': self.isAboutKong,
            'cur_tile': self.curTile,
            'tile_from': self.tileFrom,
            'valid_actions': list(getattr(self, 'valid', [])),
            'last_request': self.lastRequest,
        }
    
    def _hand_embedding_update(self):
        self.obs[self.OFFSET_OBS['HAND'] : ] = 0
        d = defaultdict(int)
        for tile in self.hand:
            d[tile] += 1
        for tile in d:
            self.obs[self.OFFSET_OBS['HAND'] : self.OFFSET_OBS['HAND'] + d[tile], self.OFFSET_TILE[tile]] = 1
    
    def _check_mahjong(self, winTile, isSelfDrawn = False, isAboutKong = False):
        try:
            fans = MahjongFanCalculator(
                pack = tuple(self.packs[0]),
                hand = tuple(self.hand),
                winTile = winTile,
                flowerCount = 0,
                isSelfDrawn = isSelfDrawn,
                is4thTile = self.shownTiles[winTile] == 4,
                isAboutKong = isAboutKong,
                isWallLast = self.wallLast,
                seatWind = self.seatWind,
                prevalentWind = self.prevalentWind,
                verbose = True
            )
            fanCnt = 0
            for fanPoint, cnt, fanName, fanNameEn in fans:
                fanCnt += fanPoint * cnt
            if fanCnt < 8: raise Exception('Not Enough Fans')
        except:
            return False
        return True


RICH_V1_CHANNELS = 24
RICH_V1_SHAPE = (RICH_V1_CHANNELS, 4, 9)

RICH_CHANNELS = {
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


def _rich_tile_coord(tile):
    idx = FeatureAgent.OFFSET_TILE.get(tile)
    if idx is None:
        return None
    return divmod(idx, 9)


def _rich_mark_tile(tensor, channel, tile, value=1.0):
    coord = _rich_tile_coord(tile)
    if coord is None:
        return
    suit, rank = coord
    tensor[channel, suit, rank] = value


def _rich_mark_count(tensor, channel_base, tile, count):
    coord = _rich_tile_coord(tile)
    if coord is None:
        return
    suit, rank = coord
    for i in range(min(4, int(count))):
        tensor[channel_base + i, suit, rank] = 1.0


def _rich_pack_tiles(pack):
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


def _rich_last_action_type(last_request):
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
    tensor = np.zeros(RICH_V1_SHAPE, dtype=np.float32)
    rich = rich_state or {}

    seat = rich.get('seat_wind')
    prevalent = rich.get('prevalent_wind')
    if seat is not None:
        _rich_mark_tile(tensor, RICH_CHANNELS['seat_wind'], 'F%d' % (int(seat) + 1))
    if prevalent is not None:
        _rich_mark_tile(tensor, RICH_CHANNELS['prevalent_wind'], 'F%d' % (int(prevalent) + 1))

    hand_counter = Counter(rich.get('hand', []))
    for tile, count in hand_counter.items():
        _rich_mark_count(tensor, RICH_CHANNELS['hand_count_1'], tile, count)

    packs = rich.get('packs', []) or []
    for player_idx, player_packs in enumerate(packs):
        channel = RICH_CHANNELS['self_pack'] if player_idx == 0 else RICH_CHANNELS['opponent_pack']
        for pack in player_packs:
            for tile in _rich_pack_tiles(pack):
                _rich_mark_tile(tensor, channel, tile)

    history = rich.get('history', []) or []
    for player_idx, discards in enumerate(history):
        channel = RICH_CHANNELS['self_discard'] if player_idx == 0 else RICH_CHANNELS['opponent_discard']
        for tile in discards:
            _rich_mark_tile(tensor, channel, tile)

    shown = Counter(rich.get('shown_tiles', {}) or {})
    shown.update(hand_counter)
    for tile, count in shown.items():
        _rich_mark_count(tensor, RICH_CHANNELS['visible_count_1'], tile, count)
        coord = _rich_tile_coord(tile)
        if coord is not None:
            suit, rank = coord
            tensor[RICH_CHANNELS['remaining_estimate'], suit, rank] = max(0.0, 4.0 - float(count)) / 4.0

    cur_tile = rich.get('cur_tile')
    if cur_tile:
        _rich_mark_tile(tensor, RICH_CHANNELS['current_tile'], cur_tile)

    tile_from = rich.get('tile_from')
    if tile_from is not None:
        tensor[RICH_CHANNELS['tile_from'], int(tile_from) % 4, :] = 1.0
        tensor[RICH_CHANNELS['relative_seat'], int(tile_from) % 4, :] = 1.0

    last_action = _rich_last_action_type(rich.get('last_request'))
    if last_action == 'draw':
        tensor[RICH_CHANNELS['last_action_draw'], :, :] = 1.0
    elif last_action == 'play':
        tensor[RICH_CHANNELS['last_action_play'], :, :] = 1.0
    elif last_action == 'call':
        tensor[RICH_CHANNELS['last_action_call'], :, :] = 1.0

    tile_wall = list(rich.get('tile_wall', []) or [])
    if tile_wall:
        tensor[RICH_CHANNELS['wall_remaining_self'], :, :] = max(0.0, float(tile_wall[0])) / 21.0
        if len(tile_wall) > 1:
            tensor[RICH_CHANNELS['wall_remaining_next'], :, :] = max(0.0, float(tile_wall[1])) / 21.0

    if rich.get('wall_last'):
        tensor[RICH_CHANNELS['flags'], 0, :] = 1.0
    if rich.get('is_about_kong'):
        tensor[RICH_CHANNELS['flags'], 1, :] = 1.0
    return tensor
