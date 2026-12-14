"""NFIR —— NPUForge 执行层契约 IR。

定位（见 docs/p11_compatibility.md W8）：
- 只描述“图被切成哪些段、每段落哪一端、依据是什么、产物在哪”；
- 不重复描述算子语义，算子级图仍由 npuforge.ir.Graph 负责；
- 上层前端 / 切分 / 量化 / 缓存只认这一套词汇，不再各写各的数据结构。

刻意不做的事：通用 SSA、类型推导、调度器、算子 lowering 本体。
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field

NFIR_VERSION = 1
BACKENDS = ("npu", "cpu", "gpu")


def _canonical(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class TensorSpec:
    """段边界上的一个张量。shape 必须静态。"""

    name: str
    shape: tuple
    dtype: str = "float16"

    def to_dict(self) -> dict:
        return {"name": self.name, "shape": list(self.shape), "dtype": self.dtype}

    @staticmethod
    def from_dict(d: dict) -> "TensorSpec":
        return TensorSpec(d["name"], tuple(d["shape"]), d.get("dtype", "float16"))


@dataclass(frozen=True)
class Artifact:
    """一个段对应的落盘产物。path 相对 NFGraph.root，保证跨机 hash 稳定。"""

    path: str
    kind: str = "onnx"  # onnx | ir | blob | npz | json
    tag: str = ""
    size: int = 0

    def to_dict(self) -> dict:
        return {"path": self.path, "kind": self.kind, "tag": self.tag, "size": self.size}

    @staticmethod
    def from_dict(d: dict) -> "Artifact":
        return Artifact(d["path"], d.get("kind", "onnx"), d.get("tag", ""), int(d.get("size", 0)))


@dataclass(frozen=True)
class Verdict:
    """一次落端判决：谁、落到哪、为什么。code 供检索，detail 给人看。"""

    subject: str
    backend: str
    code: str
    detail: str = ""

    def to_dict(self) -> dict:
        return {"subject": self.subject, "backend": self.backend,
                "code": self.code, "detail": self.detail}

    @staticmethod
    def from_dict(d: dict) -> "Verdict":
        return Verdict(d["subject"], d["backend"], d["code"], d.get("detail", ""))


@dataclass
class Segment:
    """图上的一段：一段连续算子，整体跑在某一端。"""

    sid: str
    index: int
    backend: str
    inputs: list = field(default_factory=list)   # list[TensorSpec]
    outputs: list = field(default_factory=list)  # list[TensorSpec]
    ops: int = 0
    artifacts: list = field(default_factory=list)  # list[Artifact]
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "sid": self.sid,
            "index": self.index,
            "backend": self.backend,
            "inputs": [t.to_dict() for t in self.inputs],
            "outputs": [t.to_dict() for t in self.outputs],
            "ops": self.ops,
            "artifacts": [a.to_dict() for a in self.artifacts],
            "note": self.note,
        }

    @staticmethod
    def from_dict(d: dict) -> "Segment":
        return Segment(
            d["sid"], int(d["index"]), d["backend"],
            [TensorSpec.from_dict(t) for t in d.get("inputs", [])],
            [TensorSpec.from_dict(t) for t in d.get("outputs", [])],
            int(d.get("ops", 0)),
            [Artifact.from_dict(a) for a in d.get("artifacts", [])],
            d.get("note", ""),
        )


@dataclass
class Link:
    """段间数据流。src 段的某个输出张量喂给 dst 段。"""

    src: str
    dst: str
    tensor: str

    def to_dict(self) -> dict:
        return {"src": self.src, "dst": self.dst, "tensor": self.tensor}

    @staticmethod
    def from_dict(d: dict) -> "Link":
        return Link(d["src"], d["dst"], d["tensor"])


@dataclass
class NFGraph:
    """一个模型的执行契约。"""

    name: str
    root: str = ""
    segments: list = field(default_factory=list)
    links: list = field(default_factory=list)
    verdicts: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    # ---- 结构 ----
    def segment(self, sid: str) -> Segment:
        for s in self.segments:
            if s.sid == sid:
                return s
        raise KeyError(f"没有段 {sid}")

    def backend_of(self, sid: str) -> str:
        return self.segment(sid).backend

    def pending(self) -> list:
        """还存在未落盘产物的段（编译/导出没做完）。"""
        return [s.sid for s in self.segments
                if not s.artifacts or any(a.size == 0 for a in s.artifacts)]

    def summary(self) -> str:
        counts = {}
        for s in self.segments:
            counts[s.backend] = counts.get(s.backend, 0) + 1
        ops = sum(s.ops for s in self.segments)
        back = " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        return (f"NFGraph {self.name}: {len(self.segments)} 段 / {ops} 算子 [{back}] "
                f"pending={len(self.pending())} hash={self.graph_hash()[:12]}")

    # ---- 序列化 ----
    def to_dict(self, with_hash: bool = False) -> dict:
        d = {
            "format": "nfir",
            "version": NFIR_VERSION,
            "name": self.name,
            "segments": [s.to_dict() for s in self.segments],
            "links": [l.to_dict() for l in self.links],
            "verdicts": [v.to_dict() for v in self.verdicts],
            "meta": dict(sorted(self.meta.items())),
        }
        if with_hash:
            d["graph_hash"] = self.graph_hash()
        return d

    @staticmethod
    def from_dict(d: dict, root: str = "") -> "NFGraph":
        if d.get("format") != "nfir":
            raise ValueError(f"不是 NFIR 文件：format={d.get('format')!r}")
        if int(d.get("version", 0)) != NFIR_VERSION:
            raise ValueError(f"NFIR 版本不匹配：{d.get('version')} != {NFIR_VERSION}")
        return NFGraph(
            name=d["name"],
            root=root,
            segments=[Segment.from_dict(x) for x in d.get("segments", [])],
            links=[Link.from_dict(x) for x in d.get("links", [])],
            verdicts=[Verdict.from_dict(x) for x in d.get("verdicts", [])],
            meta=d.get("meta", {}),
        )

    def graph_hash(self) -> str:
        """结构指纹：只覆盖段/边/判决/元信息，不含绝对路径、字节数与时间。

        产物 size 刻意抹掉——它是"这批文件多大"，不是"图长什么样"。
        带着它算，同一张图换个还没生成产物的目录就会得到不同 hash。
        """
        d = self.to_dict()
        for s in d["segments"]:
            for a in s["artifacts"]:
                a["size"] = 0
        return hashlib.sha256(_canonical(d).encode("utf-8")).hexdigest()

    # ---- 落盘 ----
    def save(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(with_hash=True), f, ensure_ascii=False, indent=2)
        return path

    @staticmethod
    def load(path: str) -> "NFGraph":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return NFGraph.from_dict(d, root=os.path.dirname(os.path.abspath(path)))


def artifact_of(root: str, path: str, kind: str = "onnx", tag: str = "") -> Artifact:
    """按真实文件生成 Artifact；不存在就记 size=0，让 pending() 能发现。"""
    full = path if os.path.isabs(path) else os.path.join(root, path)
    size = os.path.getsize(full) if os.path.exists(full) else 0
    rel = os.path.relpath(full, root).replace("\\", "/")
    return Artifact(rel, kind, tag, size)