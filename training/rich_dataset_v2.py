from bisect import bisect_right

import numpy as np
from torch.utils.data import Dataset

from rich_augment_v2 import augment_suit_sample_v2


class MahjongGBRichV2Dataset(Dataset):
    def __init__(self, data_dir='data_rich_v2', begin=0, end=1, suit_augment=False, return_weight=False):
        import json
        with open('%s/count.json' % data_dir) as f:
            self.match_samples = json.load(f)
        self.total_matches = len(self.match_samples)
        self.begin = int(begin * self.total_matches)
        self.end = int(end * self.total_matches)
        self.match_samples = self.match_samples[self.begin:self.end]
        self.matches = len(self.match_samples)
        self.samples = sum(self.match_samples)
        self.suit_augment = bool(suit_augment)
        self.return_weight = bool(return_weight)
        t = 0
        for i, count in enumerate(self.match_samples):
            self.match_samples[i] = t
            t += count
        self.cache = {'rich_obs': [], 'mask': [], 'act': []}
        self.sample_weight = []
        for i in range(self.matches):
            if i % 128 == 0:
                print('loading rich_v2', i)
            path = '%s/%d.npz' % (data_dir, i + self.begin)
            d = np.load(path)
            missing = {'rich_obs', 'mask', 'act'} - set(d.files)
            if missing:
                raise RuntimeError('%s is not rich_v2 data, missing %s' % (path, sorted(missing)))
            for key in self.cache:
                self.cache[key].append(d[key])
            if self.return_weight:
                if 'sample_weight' in d.files:
                    self.sample_weight.append(d['sample_weight'].astype(np.float32))
                else:
                    self.sample_weight.append(np.ones(d['act'].shape, dtype=np.float32))

    def __len__(self):
        return self.samples

    def __getitem__(self, index):
        match_id = bisect_right(self.match_samples, index, 0, self.matches) - 1
        sample_id = index - self.match_samples[match_id]
        obs = self.cache['rich_obs'][match_id][sample_id].astype(np.float32)
        mask = self.cache['mask'][match_id][sample_id].copy()
        act = int(self.cache['act'][match_id][sample_id])
        if self.suit_augment:
            obs, mask, act = augment_suit_sample_v2(obs, mask, act)
        if self.return_weight:
            weight = np.float32(self.sample_weight[match_id][sample_id])
            return obs, mask, act, weight
        return obs, mask, act
