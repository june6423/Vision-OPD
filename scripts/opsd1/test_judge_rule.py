"""Judge rules of tables_opsd.py: "repository" is eval/cal_acc.py:is_correct, "yes_or_yes_dot" adds "yes."."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tables_opsd as TO  # noqa: E402

CASES = {"yes": True, "Yes": True, " Yes\n": True, "Yes.": True, "yes.": True, " Yes. ": True,
         "No": False, "No.": False, "Yes, the answer is B.": False, "": False, "Yes..": False}


def test_yes_or_yes_dot():
    rule = TO.JUDGE_RULES["yes_or_yes_dot"]
    for text, expected in CASES.items():
        assert rule({"judge": text}) is expected, text
    assert rule({}) is False


def test_repository_rule_unchanged():
    rule = TO.JUDGE_RULES["repository"]
    assert rule({"judge": "Yes"}) is True
    assert rule({"judge": "Yes."}) is False
    assert rule({"judge": "yes."}) is False


if __name__ == "__main__":
    test_yes_or_yes_dot()
    test_repository_rule_unchanged()
    print("test_judge_rule: 2 of 2 pass")
