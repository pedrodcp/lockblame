# lockblame

lockblame finds which change to an LLM serving stack caused a release to get worse. This glossary fixes the words used for a release, the changes between two releases, and the outcome of comparing them.

## Language

### Releases

**Lock**:
A record of every part of a serving stack that can change what the model answers or how fast, each part identified by its content hash. One Lock describes exactly one release.
_Avoid_: Lockfile, manifest, snapshot, bundle

**Dimension**:
One part of a Lock that can change on its own, such as the adapter, the chat template or the serving engine version.
_Avoid_: Axis, component, variable, field

**Change**:
A Dimension whose value differs between two Locks.
_Avoid_: Diff, delta, modification

**Good Lock**:
A Lock known to pass, used as the starting point of a search.
_Avoid_: Baseline, reference, last known good

**Bad Lock**:
A Lock that shows a Regression against the Good Lock.
_Avoid_: Candidate, broken release

### Measuring

**Probe**:
One measurement of one Lock against the eval set.
_Avoid_: Trial, run, test, experiment

**Noise band**:
The range by which Probe results differ when the Lock is the same.
_Avoid_: Tolerance, threshold, margin, variance

**Regression**:
A drop in quality or speed between two Locks that is larger than the Noise band.
_Avoid_: Degradation, failure, bug

**Verdict**:
The outcome of comparing two Locks: pass, fail, or within noise.
_Avoid_: Result, status, decision

### Finding the cause

**Culprit**:
The smallest set of Changes that reproduces a Regression. It can hold more than one Change.
_Avoid_: Root cause, offender, bad commit

**Interaction**:
A Culprit of two or more Changes, where none of them causes the Regression alone.
_Avoid_: Combination bug, conflict

### Proving the tool

**Seeded fault**:
A Change with a known bad effect, planted on purpose to check that the tool finds it.
_Avoid_: Injected bug, mutation, chaos test

**False blame**:
A Culprit named when no Regression exists.
_Avoid_: False positive, false alarm

**Scoreboard**:
The published record of Seeded faults found, Probes used and False blames.
_Avoid_: Benchmark, leaderboard, results table
