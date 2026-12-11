"""Check that a second start of the training keeps the rows of train_metrics.jsonl that the first start wrote.

Run: python scripts/muon1/test_file_logger.py
"""

import importlib.util
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TRACKING = os.path.join(HERE, "..", "..", "verl", "utils", "tracking.py")


def load_tracking():
    # load the file alone, so that the test does not import the verl package
    spec = importlib.util.spec_from_file_location("tracking_under_test", TRACKING)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    tracking = load_tracking()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "train_metrics.jsonl")
        os.environ["VERL_FILE_LOGGER_PATH"] = path
        for steps in ([0, 1], [2]):  # start 1 logs steps 0 and 1, start 2 resumes and logs step 2
            logger = tracking.FileLogger("p", "e")
            for s in steps:
                logger.log({"m": float(s)}, step=s)
            logger.finish()
        with open(path) as f:
            got = [json.loads(line)["step"] for line in f]
    ok = got == [0, 1, 2]
    print(json.dumps({"steps": got, "pass": ok}))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
