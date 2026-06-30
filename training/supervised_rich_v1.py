import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from rich_dataset import MahjongGBRichDataset
from rich_feature import RICH_V1_CHANNELS


def policy_loss(logits, mask, act, label_smoothing=0.0):
    act = act.long()
    if label_smoothing <= 0:
        return F.cross_entropy(logits, act)
    log_probs = F.log_softmax(logits, dim=1)
    nll = -log_probs.gather(1, act.view(-1, 1)).squeeze(1)
    legal = mask.float()
    legal_count = legal.sum(dim=1).clamp_min(1.0)
    smooth = -(log_probs * legal).sum(dim=1) / legal_count
    loss = (1.0 - label_smoothing) * nll + label_smoothing * smooth
    return loss.mean()


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(width, width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(True),
            nn.Conv2d(width, width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width),
        )

    def forward(self, x):
        return F.relu(x + self.net(x), inplace=True)


class RichV1Policy(nn.Module):
    def __init__(self, channels=RICH_V1_CHANNELS, width=192, blocks=6, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(channels, width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(True),
        )
        self.blocks = nn.Sequential(*[ResidualBlock(width) for _ in range(blocks)])
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(width * 4 * 9, 512),
            nn.ReLU(True),
            nn.Dropout(dropout),
            nn.Linear(512, 235),
        )

    def forward(self, input_dict):
        self.train(mode=input_dict.get('is_training', False))
        obs = input_dict['obs']['observation'].float()
        logits = self.head(self.blocks(self.stem(obs)))
        mask = input_dict['obs']['action_mask'].float()
        inf_mask = torch.clamp(torch.log(mask), -1e38, 1e38)
        return logits + inf_mask


def main():
    parser = argparse.ArgumentParser(description='Train rich_v1 supervised policy.')
    parser.add_argument('--data-dir', default='data_rich_v1')
    parser.add_argument('--checkpoint-dir', default='model/checkpoint_rich_v1')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--split-ratio', type=float, default=0.9)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight-decay', type=float, default=2e-4)
    parser.add_argument('--width', type=int, default=192)
    parser.add_argument('--blocks', type=int, default=6)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--save-every', type=int, default=1)
    parser.add_argument('--init-checkpoint', default='')
    parser.add_argument('--best-acc', type=float, default=-1.0)
    parser.add_argument('--suit-augment', action='store_true')
    parser.add_argument('--label-smoothing', type=float, default=0.0)
    parser.add_argument('--grad-clip', type=float, default=0.0)
    parser.add_argument('--seed', type=int, default=20260617)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device.startswith('cuda'):
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    train_dataset = MahjongGBRichDataset(args.data_dir, 0, args.split_ratio, suit_augment=args.suit_augment)
    valid_dataset = MahjongGBRichDataset(args.data_dir, args.split_ratio, 1, suit_augment=False)
    loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=args.device.startswith('cuda'))
    vloader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=args.device.startswith('cuda'))

    model = RichV1Policy(width=args.width, blocks=args.blocks, dropout=args.dropout).to(args.device)
    if args.init_checkpoint:
        state = torch.load(args.init_checkpoint, map_location=args.device)
        model.load_state_dict(state, strict=True)
        print('Loaded init checkpoint:', args.init_checkpoint)
    print('RichV1 params:', sum(p.numel() for p in model.parameters()))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=2, factor=0.5)

    best_acc = args.best_acc
    for epoch in range(args.epochs):
        print('Epoch', epoch + 1, '/', args.epochs)
        model.train(True)
        for i, batch in enumerate(loader):
            obs, mask, act = batch
            logits = model({
                'is_training': True,
                'obs': {
                    'observation': obs.to(args.device, non_blocking=True),
                    'action_mask': mask.to(args.device, non_blocking=True),
                },
            })
            mask_device = mask.to(args.device, non_blocking=True)
            act_device = act.to(args.device, non_blocking=True)
            loss = policy_loss(logits, mask_device, act_device, args.label_smoothing)
            if i % 128 == 0:
                print('Iteration %d/%d policy_loss %.6f' % (i, len(loader), loss.item()))
            optimizer.zero_grad()
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        correct = 0
        model.eval()
        for obs, mask, act in vloader:
            with torch.no_grad():
                logits = model({
                    'is_training': False,
                    'obs': {
                        'observation': obs.to(args.device, non_blocking=True),
                        'action_mask': mask.to(args.device, non_blocking=True),
                    },
                })
                pred = logits.argmax(dim=1)
                correct += torch.eq(pred, act.to(args.device, non_blocking=True)).sum().item()
        acc = correct / max(1, len(valid_dataset))
        print('Validate acc:', acc)
        torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, 'last.pkl'))
        if args.save_every > 0 and (epoch + 1) % args.save_every == 0:
            torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, '%d.pkl' % epoch))
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, 'best.pkl'))
        scheduler.step(acc)


if __name__ == '__main__':
    main()
