import os
import warnings
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
warnings.filterwarnings('ignore', category=FutureWarning)

# Agent part
from feature import FeatureAgent, build_rich_v1

# Model part
from model import RichV1Policy

# Botzone interaction
import numpy as np
import torch

try:
    torch.set_num_threads(1)
except Exception:
    pass


MODEL = None
MODEL_LOAD_FAILED = False
MODEL_PATH = '/data/v5/v5_best.pkl'
MODEL_PATHS = [
    '/data/v5/v5_best.pkl',
    '/data/V5/v5_best.pkl',
    '/data/v5/v5_best.pt',
    '/data/V5/v5_best.pt',
    '/data/v4/rich_v1_best.pkl',
    '/data/V4/rich_v1_best.pkl',
    '/data/v4/rich_v1_best.pt',
    '/data/V4/rich_v1_best.pt',
]


def fallback_response(obs):
    mask = obs['action_mask']
    if len(mask) > 1 and mask[1] > 0:
        return 'Hu'
    if len(mask) > 0 and mask[0] > 0:
        return 'Pass'
    for action, value in enumerate(mask):
        if value > 0:
            return agent.action2response(action)
    return 'Pass'


def get_model():
    global MODEL, MODEL_LOAD_FAILED
    if MODEL is not None or MODEL_LOAD_FAILED:
        return MODEL
    for path in MODEL_PATHS:
        if not os.path.exists(path):
            continue
        try:
            model = RichV1Policy(width=128, blocks=4, dropout=0.08)
            ckpt = torch.load(path, map_location = torch.device('cpu'))
            model.load_state_dict(ckpt)
            model.eval()
            MODEL = model
            return MODEL
        except Exception:
            pass
    MODEL_LOAD_FAILED = True
    MODEL = None
    return MODEL


def obs2response(obs):
    model = get_model()
    if model is None:
        return fallback_response(obs)
    rich_obs = build_rich_v1(obs.get('rich_state'))
    try:
        logits = model({'is_training': False, 'obs': {'observation': torch.from_numpy(np.expand_dims(rich_obs, 0)), 'action_mask': torch.from_numpy(np.expand_dims(obs['action_mask'], 0))}})
        action = logits.detach().numpy().flatten().argmax()
        return agent.action2response(action)
    except Exception:
        return fallback_response(obs)

import sys

if __name__ == '__main__':
    input() # 1
    angang = None
    zimo = False
    while True:
        request = input()
        while not request.strip(): request = input()
        t = request.split()
        if t[0] == '0':
            seatWind = int(t[1])
            agent = FeatureAgent(seatWind)
            agent.request2obs('Wind %s' % t[2])
            print('PASS')
        elif t[0] == '1':
            agent.request2obs(' '.join(['Deal', *t[5:]]))
            print('PASS')
        elif t[0] == '2':
            obs = agent.request2obs('Draw %s' % t[1])
            response = obs2response(obs)
            t = response.split()
            if t[0] == 'Hu':
                print('HU')
            elif t[0] == 'Play':
                print('PLAY %s' % t[1])
            elif t[0] == 'Gang':
                print('GANG %s' % t[1])
                angang = t[1]
            elif t[0] == 'BuGang':
                print('BUGANG %s' % t[1])
        elif t[0] == '3':
            p = int(t[1])
            if t[2] == 'DRAW':
                agent.request2obs('Player %d Draw' % p)
                zimo = True
                print('PASS')
            elif t[2] == 'GANG':
                if p == seatWind and angang:
                    agent.request2obs('Player %d AnGang %s' % (p, angang))
                elif zimo:
                    agent.request2obs('Player %d AnGang' % p)
                else:
                    agent.request2obs('Player %d Gang' % p)
                print('PASS')
            elif t[2] == 'BUGANG':
                obs = agent.request2obs('Player %d BuGang %s' % (p, t[3]))
                if p == seatWind:
                    print('PASS')
                else:
                    response = obs2response(obs)
                    if response == 'Hu':
                        print('HU')
                    else:
                        print('PASS')
            else:
                zimo = False
                if t[2] == 'CHI':
                    agent.request2obs('Player %d Chi %s' % (p, t[3]))
                elif t[2] == 'PENG':
                    agent.request2obs('Player %d Peng' % p)
                obs = agent.request2obs('Player %d Play %s' % (p, t[-1]))
                if p == seatWind:
                    print('PASS')
                else:
                    response = obs2response(obs)
                    t = response.split()
                    if t[0] == 'Hu':
                        print('HU')
                    elif t[0] == 'Pass':
                        print('PASS')
                    elif t[0] == 'Gang':
                        print('GANG')
                        angang = None
                    elif t[0] in ('Peng', 'Chi'):
                        obs = agent.request2obs('Player %d '% seatWind + response)
                        response2 = obs2response(obs)
                        print(' '.join([t[0].upper(), *t[1:], response2.split()[-1]]))
                        agent.request2obs('Player %d Un' % seatWind + response)
        print('>>>BOTZONE_REQUEST_KEEP_RUNNING<<<')
        sys.stdout.flush()
