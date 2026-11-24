"""One check for every requirement of `quality.yaml` (`requires:`): the planner compiles each requirement into a row of this
check on the consuming step, with the fact, the criterion, the consequence and the remedy as its parameters, and the engine
judges it (hicagent.quality). A unit that meets the criterion passes; one that does not is `unchecked` (the step runs, the unit
is named) or `unavailable` (the consumer's branch cannot be answered, with the remedy; the run goes on)."""
from hicagent.asset_api import Verdict, judge_quality


def judge(facts, params):
    return [Verdict(*row) for row in judge_quality(facts.quality_units(params['fact']), params)]
