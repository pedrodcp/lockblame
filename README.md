# lockblame

Finds which change broke an LLM serving release.

You give it a release that passed and one that failed. It tells you which change caused the failure, even when two changes are fine alone and only fail together. If the difference is just noise, it says so and blames nothing.

## Status

The code is complete and tested with a fake server. It has not run on a real GPU yet, so there are no results here.

## How to use it

You need Python 3.9 or newer, Helm, and `kubectl` access to a cluster with a GPU.

```
pip install -e .
lockblame snapshot --eval eval.jsonl > prod.lock   # record what production serves now
lockblame noise prod.lock                          # measure how much identical runs differ
lockblame compare prod.lock bad.lock               # pass, fail or within noise
lockblame find prod.lock bad.lock --by-cost        # find the change that broke it
```

The words are explained in [GLOSSARY.md](GLOSSARY.md), and the design in [GUIDE.md](GUIDE.md).

## How it is tested

`faults/` has small changes with a known effect. Some break the release on purpose, and some are harmless. These scripts use them to check the tool on a real cluster:

| Script | What it does |
|---|---|
| `scripts/alone.sh` | Compares each file alone with production |
| `scripts/hidden.sh` | Hides each fault among four harmless changes and searches for it |
| `scripts/no-change.sh` | Searches 20 times when nothing changed, to count false blames |
| `scripts/pairs.sh` | Looks for two weak faults that only fail together |

Run them from the root of this repository, with `prod.lock` and its noise band there. The adapter faults need a trained adapter first. The scripts leave the probe server running, so remove it at the end:

```
lockblame scoreboard runs > scoreboard.md
helm -n lockblame uninstall lockblame-probe --wait
```
