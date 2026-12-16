#!/usr/bin/env python3
"""Explicit weighted loss over frozen metric inputs; no model or refolding.

Each --term ALIAS=WEIGHT contributes weight * candidate['metrics'][alias].
Lower objective_loss is better. Negative weights reward larger source values;
positive weights penalize larger source values. Coefficients also specify the
relative scale: there is no implicit normalization, sign inversion, threshold,
missing-value substitution or averaging across models/replicates.
"""
from __future__ import annotations

import argparse
import math


class TermAction(argparse.Action):
    def __call__(self, parser, namespace, value, option_string=None):
        alias, separator, number = value.partition("=")
        try:
            weight = float(number)
        except ValueError:
            parser.error(f"invalid term {value!r}; expected ALIAS=finite-WEIGHT")
        if not separator or not alias.strip() or alias != alias.strip() or not math.isfinite(weight):
            parser.error(f"invalid term {value!r}; expected ALIAS=finite-WEIGHT")
        terms = getattr(namespace, self.dest, None)
        if terms is None:
            terms = {}
            setattr(namespace, self.dest, terms)
        if alias in terms:
            parser.error(f"duplicate metric alias: {alias}")
        terms[alias] = weight


def contributions(metrics, terms):
    from bindocracy_io import RejectCandidate

    for alias, weight in terms.items():
        value = metrics.get(alias)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise RejectCandidate(f"required metric {alias!r} is absent or nonfinite")
        yield weight * value


def score(candidate, args):
    return {"objective_loss": math.fsum(contributions(candidate.get("metrics", {}), args.term))}


def main():
    from bindocracy_io import run_scoring

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--term", required=True, action=TermAction, metavar="ALIAS=WEIGHT")
    return run_scoring(score, parser=parser)


if __name__ == "__main__":
    raise SystemExit(main())
