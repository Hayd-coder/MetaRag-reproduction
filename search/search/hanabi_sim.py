# hanabi_sim.py
# See notebook for detailed comments. This file contains the same simulator used above.
import random
from collections import Counter

COLORS = ['R','G','B','Y','W']
RANKS = [1,2,3,4,5]
MULT = {1:3, 2:2, 3:2, 4:2, 5:1}
DECK_TEMPLATE = [(c, r) for c in COLORS for r in RANKS for _ in range(MULT[r])]
HAND_SIZE = 4

class CardInfo:
    def __init__(self, possibilities=None):
        self.poss = set(possibilities) if possibilities is not None else set((c,r) for c in COLORS for r in RANKS)

class GameState:
    def __init__(self, rng):
        self.rng = rng
        self.deck = DECK_TEMPLATE.copy()
        rng.shuffle(self.deck)
        self.players = [[] for _ in range(4)]
        self.knowledge = [[] for _ in range(4)]
        for p in range(4):
            for _ in range(HAND_SIZE):
                self.draw_card(p)
        self.stacks = {c: 0 for c in COLORS}
        self.discards = []
        self.clues = 8
        self.fuses = 3
        self.turn = 0
        self.final_turns_left = None
        self.score = 0
    def draw_card(self, player):
        if not self.deck:
            return False
        card = self.deck.pop()
        self.players[player].append(card)
        self.knowledge[player].append(CardInfo())
        if not self.deck and self.final_turns_left is None:
            self.final_turns_left = 4
        return True
    def remove_from_hand(self, player, idx):
        self.players[player].pop(idx)
        self.knowledge[player].pop(idx)
    def next_player(self):
        self.turn = (self.turn + 1) % 4
        if self.final_turns_left is not None:
            self.final_turns_left -= 1
    def stacks_full(self):
        return all(self.stacks[c]==5 for c in COLORS)

def exhausted_counts_from_public(gs: GameState):
    total = Counter((c,r) for c in COLORS for r in RANKS for _ in range(MULT[r]))
    for (c,r) in gs.discards:
        total[(c,r)] -= 1
    for c, rmax in gs.stacks.items():
        for r in range(1, rmax+1):
            total[(c,r)] -= 1
    return total

def prune_by_public(gs: GameState):
    exhausted = exhausted_counts_from_public(gs)
    for p in range(4):
        for ci in gs.knowledge[p]:
            ci.poss = {(c,r) for (c,r) in ci.poss if exhausted[(c,r)]>0}

def apply_hint(gs: GameState, target_player, hint_type, hint_value):
    gs.clues -= 1
    hand = gs.players[target_player]
    know = gs.knowledge[target_player]
    if hint_type == 'color':
        for i, (c,r) in enumerate(hand):
            if c == hint_value:
                know[i].poss = {(hint_value, rr) for rr in RANKS if (hint_value, rr) in know[i].poss}
            else:
                know[i].poss = {(cc, rr) for (cc, rr) in know[i].poss if cc != hint_value}
    else:
        for i, (c,r) in enumerate(hand):
            if r == hint_value:
                know[i].poss = {(cc, hint_value) for cc in COLORS if (cc, hint_value) in know[i].poss}
            else:
                know[i].poss = {(cc, rr) for (cc, rr) in know[i].poss if rr != hint_value}
    prune_by_public(gs)

def is_playable(gs: GameState, card):
    c, r = card
    return gs.stacks[c] == r - 1

def prob_playable(ci: CardInfo, gs: GameState):
    if not ci.poss: 
        return 0.0
    playable = [(c,r) for (c,r) in ci.poss if gs.stacks[c]==r-1]
    return len(playable)/len(ci.poss)

def certain_playable(ci: CardInfo, gs: GameState):
    return len(ci.poss)>0 and all(gs.stacks[c]==r-1 for (c,r) in ci.poss)

def certain_useless(ci: CardInfo, gs: GameState):
    exhausted = exhausted_counts_from_public(gs)
    for (c,r) in ci.poss:
        if gs.stacks[c] < r and exhausted[(c,r)]>0:
            return False
    return True if ci.poss else False

def risk_score(ci: CardInfo, gs: GameState):
    score = 0.0
    exhausted = exhausted_counts_from_public(gs)
    for (c,r) in ci.poss:
        w = 6.0 if r==5 else (3.0 if r==4 else 1.0)
        if gs.stacks[c]==r-1 and exhausted[(c,r)]>0:
            score += 10.0*w
        elif gs.stacks[c]>=r:
            score += 0.0
        else:
            score += 1.5*w
    return score / max(1,len(ci.poss))

def choose_discard_index(player, gs: GameState):
    know = gs.knowledge[player]
    useless = [i for i,ci in enumerate(know) if certain_useless(ci, gs)]
    if useless:
        def useless_key(i):
            poss = gs.knowledge[player][i].poss
            has5 = any(r==5 for (_,r) in poss)
            has4 = any(r==4 for (_,r) in poss)
            return (has5, has4, len(poss))
        return sorted(useless, key=useless_key)[0]
    scored = [(i, risk_score(ci, gs)) for i,ci in enumerate(know)]
    scored.sort(key=lambda x: x[1])
    return scored[0][0]

def attempt_hint_to_make_playable(player, gs: GameState):
    if gs.clues<=0: 
        return False
    for offset in range(1,4):
        tp = (player + offset) % 4
        hand = gs.players[tp]
        know = gs.knowledge[tp]
        for idx, (c,r) in enumerate(hand):
            if is_playable(gs, (c,r)):
                poss_before = know[idx].poss.copy()
                poss_color = {(c, rr) for rr in RANKS if (c, rr) in poss_before}
                poss_rank = {(cc, r) for cc in COLORS if (cc, r) in poss_before}
                if not poss_color and not poss_rank:
                    continue
                def playable_all(poss):
                    return len(poss)>0 and all(gs.stacks[cc]==rr-1 for (cc,rr) in poss)
                candidates = []
                if poss_color:
                    candidates.append(('color', c, poss_color))
                if poss_rank:
                    candidates.append(('rank', r, poss_rank))
                candidates.sort(key=lambda x: (not playable_all(x[2]), len(x[2])))
                ht, hv, _ = candidates[0]
                apply_hint(gs, tp, ht, hv)
                return True
    return False

def attempt_hint_protect_fives(player, gs: GameState):
    if gs.clues<=0:
        return False
    for offset in range(1,4):
        tp = (player + offset) % 4
        hand = gs.players[tp]
        know = gs.knowledge[tp]
        for idx, (c,r) in enumerate(hand):
            if r==5:
                poss_before = know[idx].poss.copy()
                poss_rank = {(cc, 5) for cc in COLORS if (cc,5) in poss_before}
                if poss_rank and len(poss_rank) < len(poss_before):
                    apply_hint(gs, tp, 'rank', 5)
                    return True
    return False

def attempt_hint_reveal_ones(player, gs: GameState):
    if gs.clues<=0:
        return False
    for offset in range(1,4):
        tp = (player + offset) % 4
        hand = gs.players[tp]
        know = gs.knowledge[tp]
        for idx, (c,r) in enumerate(hand):
            if r==1 and gs.stacks[c]==0:
                poss_before = know[idx].poss.copy()
                poss_rank = {(cc,1) for cc in COLORS if (cc,1) in poss_before}
                if poss_rank and len(poss_rank) < len(poss_before):
                    apply_hint(gs, tp, 'rank', 1)
                    return True
    return False

def play_card(player, idx, gs: GameState):
    card = gs.players[player][idx]
    gs.remove_from_hand(player, idx)
    if is_playable(gs, card):
        c,r = card
        gs.stacks[c] = r
        if r==5 and gs.clues<8:
            gs.clues += 1
    else:
        gs.fuses -= 1
        gs.discards.append(card)
    gs.draw_card(player)

def discard_card(player, idx, gs: GameState):
    card = gs.players[player][idx]
    gs.remove_from_hand(player, idx)
    gs.discards.append(card)
    if gs.clues < 8:
        gs.clues += 1
    gs.draw_card(player)

def take_turn(gs: GameState):
    p = gs.turn
    if gs.fuses<=0:
        return
    prune_by_public(gs)
    for i, ci in enumerate(gs.knowledge[p]):
        if certain_playable(ci, gs):
            play_card(p, i, gs)
            gs.next_player()
            return
    best_i = max(range(len(gs.knowledge[p])), key=lambda i: prob_playable(gs.knowledge[p][i], gs), default=None)
    if best_i is not None:
        best_prob = prob_playable(gs.knowledge[p][best_i], gs)
        if best_prob >= 0.7 and gs.fuses>1:
            play_card(p, best_i, gs)
            gs.next_player()
            return
    if gs.clues>0 and attempt_hint_to_make_playable(p, gs):
        gs.next_player()
        return
    if gs.clues>1 and attempt_hint_protect_fives(p, gs):
        gs.next_player()
        return
    if gs.clues>1 and attempt_hint_reveal_ones(p, gs):
        gs.next_player()
        return
    idx = choose_discard_index(p, gs)
    discard_card(p, idx, gs)
    gs.next_player()

def run_one_game(seed=None):
    rng = random.Random(seed)
    gs = GameState(rng)
    while gs.fuses>0 and not gs.stacks_full():
        if gs.final_turns_left is not None and gs.final_turns_left<=0:
            break
        take_turn(gs)
    score = sum(gs.stacks[c] for c in COLORS)
    gs.score = score
    return gs

def simulate(n=100, base_seed=42):
    results = []
    for i in range(n):
        gs = run_one_game(seed=base_seed+i)
        results.append(gs.score)
    return results

if __name__ == "__main__":
    scores = simulate(100, base_seed=20250808)
    perfect = sum(1 for s in scores if s==25)
    avg = sum(scores)/len(scores)
    from statistics import median
    med = median(scores)
    print("模拟局数:", len(scores))
    print("平均分:", round(avg,2))
    print("中位数:", med)
    print("满分（25分）通关次数:", perfect)
    print("满分通关率: {:.1f}%".format(100*perfect/len(scores)))
