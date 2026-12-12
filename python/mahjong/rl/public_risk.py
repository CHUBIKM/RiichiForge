"""Frozen public discard risk inference for complete-match evaluation."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


VERSION = 1
TYPES = ("riichi", "open", "closed")


def public_features(info, actions, analysis):
    tile = np.asarray([a.tile.type for a in actions], dtype=int)
    red = np.asarray([a.tile.red for a in actions], dtype=np.float32)
    declare = np.asarray([int(a.kind) == 1 for a in actions], dtype=np.float32)
    suited = tile < 27
    rank = tile % 9
    kinds = np.where(suited, tile // 9, 3)
    n = len(tile)
    honors = ~suited
    visible = np.bincount([t.type for t in info["concealed"]] + [t.type for t in info["dora_indicators"]], minlength=34)
    rivers = []
    for player in info["players"]:
        river = player["river"]
        types = [t.type for t, _, _ in river]
        rivers.append(types)
        for t, _, called in river:
            visible[t.type] += not called
        for m in player["melds"]:
            if int(m.kind) == 0:
                visible[m.tile:m.tile+3] += 1
            else:
                visible[m.tile] += 3 if int(m.kind) == 1 else 4
    assert (visible <= 4).all()
    dora = np.zeros(34)
    for t in info["dora_indicators"]:
        k = t.type
        successor = k//9*9 + (k+1)%9 if k < 27 else (27+(k-27+1)%4 if k < 31 else 31+(k-31+1)%3)
        dora[successor] += 1
    rows, threats = [], []
    for seat, player in enumerate(info["players"][1:], 1):
        river = rivers[seat]
        count = np.bincount(river, minlength=34)
        opens = [m for m in player["melds"] if m.open]
        group = 0 if player["riichi"] else 1 if opens else 2
        threats.append(group)
        same_river = count[tile] > 0
        suji = np.zeros(n)
        neighbors, river_neighbors = [], []
        for delta in (-3, -2, -1, 1, 2, 3):
            valid = suited & (rank + delta >= 0) & (rank + delta < 9)
            neighbor = np.clip(tile + delta, 0, 33)
            neighbors.append(np.where(valid, visible[neighbor] / 4, 0))
            river_neighbors.append(np.where(valid, count[neighbor] > 0, 0))
            if abs(delta) == 3:
                suji += valid & (count[neighbor] > 0)
        def broadcast(value):
            return np.full(n, value, dtype=np.float32)
        columns = [
            same_river, broadcast(group == 0), broadcast(group == 1), broadcast(group == 2),
            broadcast(info["dealer_relative"] == seat), broadcast(info["live_remaining"] / 70),
            broadcast(len(river) / 24), broadcast(len(opens) / 4),
            visible[tile] / 4, honors, np.minimum(rank, 8-rank)/4 * suited, suji / 2, red,
            dora[tile]/4, broadcast(info["honba"] / 8), broadcast(player["ippatsu_active"]),
            broadcast(player["double_riichi"]), declare,
            *[kinds == i for i in range(4)], *[suited & (rank == i) for i in range(9)],
            *[tile == i for i in range(27, 34)], *neighbors, *river_neighbors,
            *[np.isin(tile, rivers[j]) for j in range(4)],
            *[np.isin(tile, rivers[j][-5:]) for j in range(4)],
            np.isin(tile, river[:6]), np.isin(tile, river[-3:]),
            *[broadcast(sum(m.tile//9 == i for m in opens)/4) for i in range(4)],
            *[broadcast(sum(int(m.kind)==i for m in opens)/4) for i in range(3)],
            broadcast((player["points"] - info["players"][0]["points"])/50000),
            broadcast(info["riichi_sticks"]/8), broadcast(info["round_wind"] == 28),
            analysis[tile, 0]/6, analysis[tile, 1]/48,
            tile == info["round_wind"], tile == 27 + (info["seat_wind"]-27+seat) % 4,
        ]
        rows.append(np.column_stack(columns).astype(np.float32))
    x = np.stack(rows, axis=1)
    assert x.shape[0] == n and x.shape[1] == 3
    return x, np.asarray(threats, dtype=np.uint8)


POINT_SCALE = 8000.0


class RiskHead(nn.Module):
    def __init__(self, width, nonlinear):
        super().__init__()
        self.width = width
        self.nonlinear = nonlinear
        if nonlinear:
            self.net = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 32),
                                     nn.SiLU(), nn.Linear(32, 2))
            last = self.net[-1]
        else:
            self.net = last = nn.Linear(width, 2)
        with torch.no_grad():
            last.bias[:] = torch.tensor([-3.5, 0.4])

    def forward(self, public):
        score = self.net(public[..., :self.width])
        return score[..., 0], F.softplus(score[..., 1]).clamp_min(1e-4)


def expected_ron_payment(x, groups, head, calibration):
    logits, severity = raw_predictions(head, x)
    logits = logits + np.asarray(calibration["logit_bias"])[groups]
    probability = np.where(x[..., 0] == 0, 1 / (1 + np.exp(-np.clip(logits, -40, 40))), 0.)
    scale = np.asarray(calibration["point_scale"])[groups]
    return probability * (severity * POINT_SCALE * scale)


@torch.inference_mode()
def raw_predictions(head, public):
    flat = public.reshape(-1, public.shape[-1])
    raw = []
    amount = []
    for i in range(0, len(flat), 16384):
        x = torch.from_numpy(flat[i:i+16384].astype(np.float32))
        logits, severity = head(x)
        raw.append(logits.numpy())
        amount.append(severity.numpy())
    shape = public.shape[:-1]
    return np.concatenate(raw).reshape(shape), np.concatenate(amount).reshape(shape)


def load_model(path: Path):
    record = torch.load(path, weights_only=True, map_location="cpu")
    if record["feature_version"] != VERSION:
        raise ValueError("risk feature schema mismatch")
    model = RiskHead(record["width"], record["nonlinear"])
    model.load_state_dict(record["weights"])
    return model.eval()


def choices(score, valid, original, ukeire):
    best = np.where(valid, score, np.inf).min(1)
    ties = valid & (score == best[:,None])
    winner = np.where(ties, ukeire, -1).argmax(1)
    return np.where(ties[np.arange(len(original)),original], original, winner)


def guarded(panel, risk, margin, cap):
    rows = np.arange(len(panel["orig"]))
    orig = panel["orig"]
    original = risk[rows,orig]
    riichi = panel["types"]==0
    safe_original = panel["safe"][rows,orig] & riichi
    gains = original.sum(1)[:,None]-risk.sum(2)
    blocked = (safe_original[:,None,:] & ~panel["safe"]).any(2)
    worse = ((risk-original[:,None,:] > cap) & (panel["types"][:,None,:] < 2)).any(2)
    eligible = panel["valid"] & ~blocked & ~worse & (gains>=margin)
    eligible[rows,orig] = True
    return choices(risk.sum(2),eligible,orig,panel["u"])



class PublicRiskReranker:
    def __init__(self, root):
        profile = json.loads((root/"calibration.json").read_text())
        self.cal = profile["head"]
        self.head = load_model(root/"head.pt")
        self.cfg = json.loads((root/"prior_recalibration.json").read_text())

    def choose(self, game, decision, original, *, info=None):
        indices = [i for i,a in enumerate(decision.actions) if int(a.kind) in (0,1)]
        if original not in indices:
            return original
        if len(indices) <= 1:
            return original
        actions = [decision.actions[i] for i in indices]
        local = indices.index(original)
        tiles = [a.tile.type for a in actions]
        shanten = decision.analysis[tiles,0].astype(np.int8)
        ukeire = decision.analysis[tiles,1].astype(np.int16)
        valid = (shanten==shanten[local]) & (ukeire>=ukeire[local]-4)
        if valid.sum() <= 1:
            return original
        if info is None:
            info = game.observe_info(decision.seat)
        x, types = public_features(info, actions, decision.analysis)
        # Match the offline features and guard exactly, including float16 quantization.
        x = x.astype(np.float16)
        forecasts = expected_ron_payment(x, np.broadcast_to(types,x.shape[:2]), self.head, self.cal)
        panel = {"orig":np.asarray([local]),"valid":valid[None,:],"u":ukeire[None,:],
                 "types":types[None,:],"safe":(x[...,0]>0)[None,:,:]}
        risk=forecasts[None,:,:]*self.cfg["selection_scale"]
        picked = int(guarded(panel,risk,self.cfg["margin"],self.cfg["cap"])[0])
        assert valid[picked]
        assert not np.any((types==0)&(x[local,:,0]>0)&(x[picked,:,0]==0))
        return indices[picked]


