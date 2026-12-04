"""Command line for the decision at t_d.

    python -m bk.decide state.json                       # one state (object) or many (list); result to stdout
    python -m bk.decide states.json --out actions.json --delta 0.1
    python -m bk.decide --example cf_states.json         # write the 30 counterfactual families as example input

Input and output fields: bk/HANDOVER.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings

from . import optimise as op


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("state", nargs="?", help="JSON file with one state or a list of states")
    p.add_argument("--out", help="write the result here (default: stdout)")
    p.add_argument("--delta", type=float, default=0.1, help="bound on P(fail) for continuing (default 0.1)")
    p.add_argument("--delta-loss", type=float, default=None, help="also bound P(loss) (default: off)")
    p.add_argument("--s14-min", type=float, default=op.S14_TRUST, help="trust region on s14 (default 0.12)")
    p.add_argument("--example", metavar="FILE", help="write the 30 counterfactual families as example states")
    a = p.parse_args(argv)
    warnings.filterwarnings("ignore")
    from .policy import Policy, states_from_cf

    if a.example:
        with open(a.example, "w") as f:
            json.dump(states_from_cf(), f, indent=1)
        print("wrote", a.example)
        return
    if not a.state:
        p.error("give a state file (or --example)")
    with open(a.state) as f:
        data = json.load(f)
    pol = Policy.load()
    states = data if isinstance(data, list) else [data]
    res = []
    for s in states:
        try:
            res.append(pol.decide(s, a.delta, a.s14_min, delta_loss=a.delta_loss))
        except Exception as e:                        # one bad state must not stop a batch
            res.append({"id": s.get("id"), "error": repr(e)})
        print(f"{res[-1].get('id')}: {res[-1].get('decision', 'error')}", file=sys.stderr, flush=True)
    out = res if isinstance(data, list) else res[0]
    text = json.dumps(out, indent=1)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
