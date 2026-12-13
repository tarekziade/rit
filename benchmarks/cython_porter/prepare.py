"""Record every PorterStemmer.stem() call made by stemmed ROUGE on CNN/DailyMail.

Runs the real benchmarks/ml/rouge_lead3.py scoring loop with a recording stemmer and
saves the call stream (in order, with repeats) to build/stem_calls.pkl.
"""
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ml"))

from nltk.stem import porter  # noqa: E402

calls = []


class Recording(porter.PorterStemmer):
    def stem(self, word, to_lowercase=True):
        calls.append(word)
        return super().stem(word, to_lowercase)


porter.PorterStemmer = Recording
sys.argv = ["rouge_lead3.py", "--stemmer"]
import rouge_lead3  # noqa: E402

rouge_lead3.main()
(HERE / "build").mkdir(exist_ok=True)
with open(HERE / "build" / "stem_calls.pkl", "wb") as f:
    pickle.dump(calls, f)
print(f"{len(calls)} stem calls, {len(set(calls))} distinct words", file=sys.stderr)
