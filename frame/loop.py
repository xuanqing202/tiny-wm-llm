"""归一框架 v0：五列接口 + 一个可运行的循环。

接口：
  Artifact  (What)  read / write / snapshot / restore
  Writer    (How)   apply(artifact, candidate) -> bool
  Detector  (When)  should_modify(state) -> bool
  Proposer  (Who)   propose(state, artifact) -> [candidate]
  Guard     (Guard) accept(before, after) -> bool
"""


class Artifact:
    def read(self):
        raise NotImplementedError

    def write(self, value):
        raise NotImplementedError

    def snapshot(self):
        raise NotImplementedError

    def restore(self, snap):
        raise NotImplementedError


class DictArtifact(Artifact):
    """最简单的可写物件：一个字典（规则表、记忆表都行）。"""

    def __init__(self, value=None):
        self.value = dict(value or {})

    def read(self):
        return dict(self.value)

    def write(self, value):
        self.value = dict(value)

    def snapshot(self):
        return dict(self.value)

    def restore(self, snap):
        self.value = dict(snap)


class Writer:
    def apply(self, artifact, candidate):
        artifact.write(candidate)
        return True


class Detector:
    def should_modify(self, state):
        raise NotImplementedError


class EmptyRuleDetector(Detector):
    """When：规则表为空（或表现低于阈值）时，值得改。"""

    def __init__(self, threshold=0.9):
        self.threshold = threshold

    def should_modify(self, state):
        return state.get("score", 1.0) < self.threshold


class Proposer:
    def propose(self, state, artifact):
        raise NotImplementedError


class Guard:
    def accept(self, before, after):
        raise NotImplementedError


class BetterGuard(Guard):
    def accept(self, before, after):
        return after.get("score", 0.0) > before.get("score", 0.0) + 1e-9


class Loop:
    """观测 → 检测 → 提议 → 写入 → 验收 → 保留/回滚。"""

    def __init__(self, artifact, detector, proposer, writer, guard):
        self.artifact = artifact
        self.detector = detector
        self.proposer = proposer
        self.writer = writer
        self.guard = guard
        self.history = []

    def step(self, state, evaluate):
        if not self.detector.should_modify(state):
            return {"modified": False, "score": state.get("score")}
        before = dict(state)
        snap = self.artifact.snapshot()
        candidates = self.proposer.propose(state, self.artifact)
        best = None
        for cand in candidates:
            self.writer.apply(self.artifact, cand)
            after = evaluate(self.artifact)
            if self.guard.accept(before, after):
                best = (cand, after)
                break
            self.artifact.restore(snap)
        if best is None:
            self.artifact.restore(snap)
            rec = {"modified": False, "score": before.get("score")}
        else:
            rec = {"modified": True, "score": best[1].get("score")}
        self.history.append(rec)
        return rec
