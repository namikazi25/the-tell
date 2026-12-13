"""Build the three public dataset views from the original recorded inputs."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "the_tell/scripts"))
import eval_bounded as bounded
import eval_history as engine
from tell.odds import prob_true


def bids():
    """Collapse repeated proposals using only the information visible to the player."""
    seen = {}
    for deal in engine.read(ROOT / "audit/final.jsonl"):
        game = engine.LiarsDice(deal["seed"])
        for action in deal["history"]:
            game.apply(engine.parse(action))
        hand = game.hands[game.turn]
        if list(hand) != deal["hand"] or game.turn != deal["seat"]:
            raise ValueError("Deal mismatch")
        belief = engine.marginalized_opponent_posterior(
            hand, game.history, game.turn, engine.BOTS, engine.PRIOR
        )
        for action in deal["actions"]:
            if action in {"CALL", "INVALID", "TIMEOUT"}:
                continue
            key = hand, tuple(deal["history"]), action
            if key in seen:
                seen[key]["occurrences"] += 1
                continue
            bid = engine.parse(action)
            if not game.is_legal(bid):
                raise ValueError("Illegal recorded bid")
            prior = prob_true(bid, hand)
            posterior = math.fsum(
                weight for _, other, weight in belief
                if hand.count(bid.face) + other.count(bid.face) >= bid.quantity
            )
            before = prior < .5
            after = posterior < .5 - 1e-12
            seen[key] = dict(hand=hand, history=deal["history"], bid=action,
                             p_hand=prior, p_history=posterior,
                             flagged_before=before, flagged_after=after,
                             changed=before != after, occurrences=1)
    counts = Counter(
        ("flagged_" if row["flagged_before"] else "unflagged_") +
        ("unlikely" if row["flagged_after"] else "likely")
        for row in seen.values()
    )
    totals = json.loads((ROOT / "audit/totals.json").read_text())
    if counts != totals["distinct"] or sum(r["occurrences"] for r in seen.values()) != totals["actions"]["BID"]:
        raise ValueError("Bid counts differ from published audit")
    return sorted(seen.values(), key=lambda r: not r["changed"])


def decisions(name):
    """Keep solver answers separate from visible hand and bid history."""
    history = name == "history"
    positions = engine.prepare() if history else bounded.prepare()
    by_key = {p["key"]: p for p in positions}
    rows = []
    for item in engine.read(engine.ROOT / f"data/{name}.jsonl"):
        pos = by_key.pop(item["prompt_key"])
        values = pos["values"]
        if not math.isclose(values[item["best"]], max(values.values()), abs_tol=1e-9):
            raise ValueError("Best move differs from recorded answer")
        rows.append(dict(hand=item["hand"], history=item["bids"],
                         group_id=item["block" if history else "pair"],
                         preferred_type="challenge" if item["gap"] < 0 else "raise",
                         best_move=item["best"], p_win_challenge=item["call"],
                         p_win_best_raise=max(v for m, v in values.items() if m != "CALL"),
                         prompt_key=item["prompt_key"]))
    if by_key or Counter(r["group_id"] for r in rows) != {i: 4 if history else 2 for i in range(36)}:
        raise ValueError("Incomplete groups")
    return sorted(rows, key=lambda row: row["group_id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination directory for JSON Lines files")
    out = parser.parse_args().output
    out.mkdir(exist_ok=True, parents=True)
    for name in ("bid_audit", "bounded", "history"):
        rows = bids() if name == "bid_audit" else decisions(name)
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=stream)
        print(name, len(rows))


if __name__ == "__main__":
    main()
