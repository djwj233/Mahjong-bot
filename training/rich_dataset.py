from bisect import bisect_right

import numpy as np
from torch.utils.data import Dataset

from rich_augment import augment_suit_sample


class MahjongGBRichDataset(Dataset):
    """Dataset for rich_v1 tensors.

    Files must contain rich_obs/mask/act. Legacy obs-only npz files are rejected
    so rich_v1 experiments cannot accidentally train on 6x4x9 inputs.
    """

    def __init__(self, data_dir='data_rich_v1', begin=0, end=1, suit_augment=False):
        import json
        with open(f'{data_dir}/count.json') as f:
            self.match_samples = json.load(f)
        self.total_matches = len(self.match_samples)
        self.begin = int(begin * self.total_matches)
        self.end = int(end * self.total_matches)
        self.match_samples = self.match_samples[self.begin:self.end]
        self.matches = len(self.match_samples)
        self.samples = sum(self.match_samples)
        self.suit_augment = bool(suit_augment)
        t = 0
        for i, count in enumerate(self.match_samples):
            self.match_samples[i] = t
            t += count
        self.cache = {'rich_obs': [], 'mask': [], 'act': []}
        for i in range(self.matches):
            if i % 128 == 0:
                print('loading rich_v1', i)
            path = f'{data_dir}/{i + self.begin}.npz'
            d = np.load(path)
            missing = {'rich_obs', 'mask', 'act'} - set(d.files)
            if missing:
                raise RuntimeError(f'{path} is not rich_v1 data, missing {sorted(missing)}')
            for key in self.cache:
                self.cache[key].append(d[key])

    def __len__(self):
        return self.samples

    def __getitem__(self, index):
        match_id = bisect_right(self.match_samples, index, 0, self.matches) - 1
        sample_id = index - self.match_samples[match_id]
        obs = self.cache['rich_obs'][match_id][sample_id].astype(np.float32)
        mask = self.cache['mask'][match_id][sample_id].copy()
        act = int(self.cache['act'][match_id][sample_id])
        if self.suit_augment:
            obs, mask, act = augment_suit_sample(obs, mask, act)
        return obs, mask, act
