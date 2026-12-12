"""Seat-balanced evaluation of frozen public policies and style-aware reranking."""
import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile

import mahjong_core as core
import numpy as np
import torch

from .env import MatchEnv, hand_seed
from .inference import StyleInference, load_style_actor
from .public_risk import PublicRiskReranker
from .rewards import STYLE_PRESETS
from .style_rerank import (
    DEFAULT_PROFILE, ENABLED, EVALUATION_PROFILES, MODES, STYLES,
    closed_threat_choice, route_action, threat_stage,
)


def file_sha256(path):
    with Path(path).open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def write_result(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            json.dump(value, f, ensure_ascii=False, allow_nan=False)
            f.write("\n")
            f.flush()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def load_actor(item, name, style):
    if file_sha256(item["path"]) != item["sha256"]:
        raise ValueError(f"changed frozen weights for {name}")
    actor, _, _ = load_style_actor(item["path"], name, style)
    return actor


def ron_payments(hand, seat):
    """Recover per-winner Ron payments from net deltas and the awarded pot."""
    if hand["reason"]!="EndReason.RON" or hand["loser"]!=seat:
        return 0,0,0
    winners = hand["winners"]
    delta, riichi = hand["point_deltas"],hand["riichi"]
    pot = sum(delta)+1000*sum(riichi)
    assert pot>=0 and pot%1000==0 and winners
    nearest = min(winners,key=lambda w:(w-seat)%4)
    payments = {w:delta[w]+1000*riichi[w]-(pot if w==nearest else 0) for w in winners}
    total = -delta[seat]-1000*riichi[seat]
    assert total>0 and all(p>0 for p in payments.values()) and sum(payments.values())==total
    return total,sum(p for w,p in payments.items() if riichi[w]),int(any(riichi[w] for w in winners))



TELEMETRY = ("decisions","changes","ukeire_delta","ukeire_down","declare_kept",
             "declare_removed","declare_added","changed_while_tenpai")


class Probe:
    """Toggle only the defensive output in the same-state comparison."""
    PAIRS = ((0,1),(0,2),(1,2))

    def __init__(self, actors, source_style, stride, offset, *, modes=MODES):
        self.actors=actors
        self.source=STYLES.index(source_style)
        self.stride=stride
        self.offset=offset
        self.visits=0
        self.modes=modes
        self.data=np.zeros((3,len(modes),len(self.PAIRS),2),dtype=np.int64)

    def observe(self,game,d,original,chosen,reranker,info,stage):
        self.visits+=1
        if self.visits%self.stride!=self.offset:
            return
        actions=[original if i==self.source else a.choose(d) for i,a in enumerate(self.actors)]
        if stage==0:
            actions=[chosen if i==self.source else reranker.choose(game,d,a,info=info)
                     for i,a in enumerate(actions)]
            proposed=actions[2]
        else:
            proposed=reranker.choose(game,d,actions[2],info=info)
        for m,mode in enumerate(self.modes):
            defensive=proposed if stage in ENABLED[mode] else actions[2]
            if mode=="limited" and stage==2:
                defensive=closed_threat_choice(d,actions[2],defensive)
            picks=(*actions[:2],defensive)
            for j,(left,right) in enumerate(self.PAIRS):
                self.data[stage,m,j]+=[1,picks[left]!=picks[right]]


def evaluate_match(learner, opponents, wall, seat, reranker, mode, *, probe=None, sampled_seats=(),
                   action_observer=None, inference=None, measure_latency=False):
    env=MatchEnv(seed=wall,dealer=0,lookahead=True,max_hands=learner.max_hands,
                 observation_version=2,public_safety=True)
    if set(opponents) != set(range(4)) - {seat}:
        raise ValueError("the table must supply exactly one frozen opponent for each rival seat")
    if not set(sampled_seats) <= set(opponents):
        raise ValueError("only frozen opponent seats can sample")
    if measure_latency and inference is None:
        raise ValueError("latency measurement requires StyleInference")
    generators = {s:torch.Generator().manual_seed(hand_seed(wall,0x7310+s)) for s in sampled_seats}
    calls = {s: {"offered":0,"selected":0,"opened_hands":0} for s in opponents}
    opened = defaultdict(set)
    telemetry=np.zeros((3,len(TELEMETRY)),dtype=np.int64)
    closed_gate_rejections=0
    per_hand=defaultdict(set)
    trace=None
    timings = ([], [], [], [])
    warmup = 16

    def record_timing(stage, actor_ns, route_ns):
        nonlocal warmup
        if warmup:
            warmup -= 1
        else:
            timings[3 if stage is None else stage].append((actor_ns, route_ns))

    timing_observer = record_timing if measure_latency else None
    while (d:=env.next_decision()) is not None:
        game=env.match.game
        if d.seat != seat:
            action = opponents[d.seat].choose(d, generators.get(d.seat))
            if game.phase == core.Phase.REACTION:
                calls[d.seat]["offered"] += any(int(x.kind) in (2,3,4) for x in d.actions)
                calls[d.seat]["selected"] += int(d.actions[action].kind) in (2,3,4)
            env.step(action)
            continue
        if inference is None:
            selection = route_action(game,d,learner.choose(d),reranker,mode)
        else:
            selection = inference.select(game,d,timing_observer=timing_observer)
        original, chosen, stage, info, rejected = selection
        if action_observer is not None:
            action_observer(game,d,selection)
        if stage is not None:
            for relative, player in enumerate(info["players"][1:], 1):
                if any(m.open for m in player["melds"]):
                    opened[(seat+relative)%4].add(d.hand_number)
            closed_gate_rejections+=rejected
            if probe is not None:
                probe.observe(game,d,original,chosen,reranker,info,stage)
            changed=chosen!=original
            old,new=d.actions[original],d.actions[chosen]
            diff=int(d.analysis[new.tile.type,1]-d.analysis[old.tile.type,1]) if changed else 0
            old_decl,new_decl=int(old.kind)==1,int(new.kind)==1
            if changed:
                assert stage in ENABLED[mode]
                per_hand[d.hand_number].add(stage)
                if trace is None:
                    trace=[d.hand_number,stage,int(old.tile.type),int(new.tile.type),diff,int(old_decl),int(new_decl)]
            telemetry[stage]+=[1,changed,diff,diff<0,old_decl and new_decl,
                                old_decl and not new_decl,new_decl and not old_decl,
                                changed and d.analysis[old.tile.type,0]==0]
        env.step(chosen)
    summary=env.summary()
    score=summary["settlement"]
    assert sorted(score["placements"])==[0,1,2,3]
    hands=[]
    for i,h in enumerate(summary["hand_results"]):
        total,riichi,event=ron_payments(h,seat)
        won=h["reason"] in ("EndReason.RON","EndReason.TSUMO") and seat in h["winners"]
        tied_ryuukyoku=h["reason"]=="EndReason.EXHAUSTIVE_DRAW"
        han=h["win_han"][seat] if won else 0
        other_riichi=any(f for s,f in enumerate(h["riichi"]) if s!=seat)
        hands.append([int(won),int(total>0),total,riichi,event,int(other_riichi),int(h["riichi"][seat]),
                      int(won and h["reason"]=="EndReason.TSUMO"),int(won and h["reason"]=="EndReason.RON"),
                      int(tied_ryuukyoku),int(tied_ryuukyoku and h["exhaustive_tenpai"][seat]),
                      int(h["point_deltas"][seat]),int(han),sum(1<<k for k in per_hand[i])])
    for opponent, seen in opened.items():
        calls[opponent]["opened_hands"] = len(seen)
    result={"rank":int(score["placements"][seat])+1,"points":int(score["raw_points"][seat]),
            "hands":hands,"telemetry":telemetry.tolist(),"first_change":trace,"transitions":summary["transitions"],"calls":calls}
    if mode=="limited":
        result["closed_gate_rejections"]=closed_gate_rejections
    if measure_latency:
        result["latency_ns"] = dict(zip(("riichi","open","closed","other"),timings))
    return result




def opponent_order(slots, ordinal, learner_seat):
    shift = ordinal % 3
    rotated = slots[shift:] + slots[:shift]
    return {(learner_seat+i)%4: member for i,member in enumerate(rotated,1)}


def evaluate_shard(path, index, *, smoke=False, measure_latency=False):
    root = path.parent
    plan = json.loads(path.read_text())
    torch.set_num_threads(1)
    if not 0 <= index < len(plan["jobs"]):
        raise ValueError("shard index outside the evaluation plan")
    for filename, digest in (*plan["engine_sha256"].items(), *plan["model_sha256"].items()):
        f = Path(filename)
        if file_sha256(f if f.is_absolute() else root/f) != digest:
            raise ValueError(f"changed frozen input {filename}")
    if plan["style_vectors"] != {s:list(STYLE_PRESETS[s]) for s in STYLES}:
        raise ValueError("the frozen style vectors differ from the evaluator")
    anchor, style, walls = plan["jobs"][index]
    profiles = plan.get("profiles", [DEFAULT_PROFILE])
    mode_profiles = {}
    for profile in profiles:
        mode_profiles.setdefault(EVALUATION_PROFILES[profile][style], profile)
    modes = tuple(mode_profiles)
    if not modes:
        raise ValueError("the evaluation plan must select at least one profile")
    if "arms_by_style" in plan and list(modes) != plan["arms_by_style"][style]:
        raise ValueError("arms_by_style does not match the selected evaluation profiles")
    probe_modes = MODES
    if any(EVALUATION_PROFILES[p]["defensive"] == "limited" for p in profiles):
        probe_modes = (*MODES, "limited")
    probe_arm = "riichi" if "riichi" in modes else modes[0]
    slots = tuple(plan["tables"][anchor])
    if len(slots)!=3:
        raise ValueError("a frozen table must describe three opponents")
    frozen = {key:load_actor(plan["actors"][key],key,plan["opponent_styles"][key]) for key in set(slots)}
    reranker = PublicRiskReranker(root)
    learners = {}
    rows = []
    for ordinal,wall in (walls[:1] if smoke else walls):
        for family in ("baseline","joint-mass"):
            key = f"r{ordinal%3}/{family}"
            if key not in learners:
                learners[key] = load_actor(plan["actors"][key],key,style)
            learner = learners[key]
            alternatives = [replace(learner,style=STYLE_PRESETS[s]) for s in STYLES]
            inference = {mode:StyleInference(learner,reranker,style,profile=profile)
                         for mode,profile in mode_profiles.items()}
            for seat in (0,) if smoke else range(4):
                order = opponent_order(slots,ordinal,seat)
                rivals = {s:frozen[k] for s,k in order.items()}
                probe = Probe(alternatives,style,plan["probe_stride"],
                              (ordinal+seat+STYLES.index(style)*7)%plan["probe_stride"],modes=probe_modes)
                sampled = [s for s,k in order.items() if k in plan.get("sampled_opponents",[])]
                arms = {m:evaluate_match(learner,rivals,wall,seat,reranker,m,
                                        probe=probe if m==probe_arm else None, sampled_seats=sampled,
                                        inference=inference[m], measure_latency=measure_latency) for m in modes}
                rows.append({"ordinal":ordinal,"wall":wall,"learner":key,"seat":seat,
                             "opponents":order,"arms":arms,"probe":probe.data.tolist()})
    result={"plan_sha256":file_sha256(path),"shard":index,"anchor":anchor,"style":style,
            "profiles":profiles,"modes":list(modes),"probe_modes":list(probe_modes),"rows":rows}
    if not smoke:
        assert len(rows)==8*len(walls)
        write_result(root/"data"/f"{index:03d}.json",result)
    print(anchor,style,index,len(rows),"paired sets",flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",type=Path,required=True)
    parser.add_argument("--shard",type=int,required=True)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    evaluate_shard(args.plan,args.shard,smoke=args.smoke)


if __name__=="__main__":
    main()
