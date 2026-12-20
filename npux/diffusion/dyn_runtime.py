"""「通用语言」动态权重 UNet 运行时。

与 TemplateUNetRuntime 的区别：
  * 每个段编译成不带权重的 blob（权重是 graph input），一次编译长期复用；
  * 原始权重（f16，可叠加 LoRA）放在一块 zeMemAllocHost 的 DRAM 池里；
  * 建图时用 zeGraphSetArgumentValue 把每个权重输入直接绑定到池里的地址（零拷贝），
    运行期只喂 x/emb/ctx 等激活，不需要每步翻译/重打包。
"""
from __future__ import annotations

import gc
import json
import os
import threading
import time

import numpy as np
import torch
from safetensors import safe_open

from .. import zero
from . import seg_compile as SC
from .lora import LoraSet


_RES_MAP = {
    "n1.": "in_layers.0.", "c1.": "in_layers.2.", "emb.": "emb_layers.1.",
    "n2.": "out_layers.0.", "c2.": "out_layers.3.", "skip.": "skip_connection.",
}
_TR_FIXED = {"norm.": "norm.", "pin.": "proj_in.", "pout.": "proj_out."}


def _map_res(wn):
    for a, b in _RES_MAP.items():
        if wn.startswith(a):
            return b + wn[len(a):]
    raise KeyError(wn)


def _map_tr(wn):
    for a, b in _TR_FIXED.items():
        if wn.startswith(a):
            return b + wn[len(a):]
    if not wn.startswith("blocks."):
        raise KeyError(wn)
    rest = wn[len("blocks."):]
    bidx, tail = rest.split(".", 1)
    for a, b in (("n1.", "norm1."), ("n2.", "norm2."), ("n3.", "norm3."),
                 ("proj.", "ff.net.0.proj."), ("ff.", "ff.net.2.")):
        if tail.startswith(a):
            return f"transformer_blocks.{bidx}.{b}{tail[len(a):]}"
    if tail.startswith(("a1.", "a2.")):
        src = "attn1." if tail.startswith("a1.") else "attn2."
        sub = tail[3:]
        for a, b in (("q.", "to_q."), ("k.", "to_k."), ("v.", "to_v."),
                     ("o.", "to_out.0.")):
            if sub.startswith(a):
                return f"transformer_blocks.{bidx}.{src}{b}{sub[len(a):]}"
    raise KeyError(wn)


def _ckpt_param_key(kind, pre, wn):
    """动态 blob 里模块相对参数名 → checkpoint 里的完整参数名。"""
    if kind in ("conv_in", "down"):
        return pre + wn
    if kind == "res":
        return pre + _map_res(wn)
    if kind == "tr":
        return pre + _map_tr(wn)
    if kind == "mid":
        if wn.startswith("res0."):
            return pre + "0." + _map_res(wn[5:])
        if wn.startswith("tr."):
            return pre + "1." + _map_tr(wn[3:])
        if wn.startswith("res1."):
            return pre + "2." + _map_res(wn[5:])
        raise KeyError(wn)
    if kind == "up":
        if wn.startswith("res."):
            return pre + "0." + _map_res(wn[4:])
        if wn.startswith("tr."):
            return pre + "1." + _map_tr(wn[3:])
        if wn.startswith("up.conv."):
            return pre + "2.conv." + wn[len("up.conv."):]
        raise KeyError(wn)
    if kind == "out":
        if wn.startswith("gn."):
            return pre + "0." + wn[3:]
        if wn.startswith("conv."):
            return pre + "2." + wn[5:]
        raise KeyError(wn)
    raise ValueError(kind)


class DynamicUNetRuntime:
    def __init__(self, ckpt, index_path, loras=None, log=print, load_graphs=True,
                 transpose=True, keep_heavy=False, keep_segs=None,
                 keep_shared=None, prefetch=None, prefetch_ahead=None,
                 overlap_close=None):
        self.ckpt = ckpt
        self.index_path = os.environ.get("NPUX_DYN_INDEX") or index_path
        self.loras = loras
        self.log = log
        self.transpose = transpose
        self.keep_heavy = keep_heavy
        self.keep_segs = set(keep_segs or [])
        self.keep_segs.update(
            s.strip() for s in os.environ.get("NPUX_DYN_KEEP", "").split(",") if s.strip())
        if keep_shared is None:
            keep_shared = os.environ.get("NPUX_DYN_KEEP_SHARED", "0") == "1"
        if prefetch is None:
            prefetch = os.environ.get("NPUX_DYN_PREFETCH", "1") != "0"
        if prefetch_ahead is None:
            prefetch_ahead = int(os.environ.get("NPUX_DYN_PREFETCH_AHEAD", "2"))
        if overlap_close is None:
            overlap_close = os.environ.get("NPUX_DYN_OVERLAP_CLOSE", "1") != "0"
        self.keep_shared = keep_shared
        self.share_groups = os.environ.get("NPUX_DYN_SHARE", "1") != "0"
        self.prefetch = prefetch
        self.prefetch_ahead = max(0, prefetch_ahead)
        self.overlap_close = overlap_close
        self.rt = zero.Runtime()
        self.pool = None
        self.weight_index = {}   # checkpoint 参数全名 -> {segment,name,offset,nbytes,shape}
        self.local_index = {}    # "<segment>/<local>" -> 同上
        self.nets = {}
        self._heavy = {}
        self._meta = {}
        self._shared = {}
        self._seg_group = {}
        self._prefetch = None
        self._pending_close = None
        self._closing_handle = None
        self._loads = 0
        self.segs = []
        self.load_time = 0.0
        self.pool_fill_time = 0.0
        self.graph_load_time = 0.0
        with open(self.index_path, encoding="utf-8") as f:
            self.index = json.load(f)
        self._build_order()
        self.total_bytes = int(self.index["total_bytes"])
        self.pool_ptr = None
        if load_graphs:
            self.load()

    def _build_order(self):
        """按 run() 实际调用顺序列出 index 里的全部段（融合后 23 段；仅用于预取/延迟 close）。"""
        order = []
        for s in self.index["segments"]:
            if s["kind"] in ("conv_in", "res", "tr", "down"):
                order.append(s["name"])
        for s in self.index["segments"]:
            if s["kind"] == "mid":
                order.append(s["name"])
        for s in self.index["segments"]:
            if s["kind"] in ("up", "up3"):
                order.append(s["name"])
        for s in self.index["segments"]:
            if s["kind"] == "out":
                order.append(s["name"])
        if len(order) != len(self.index["segments"]):
            raise RuntimeError("unexpected segment order/types")
        self._order = order
        self._order_idx = {n: i for i, n in enumerate(order)}

    # ---------------------------------------------------------------- 加载
    def load(self, with_graphs=True):
        t_all = time.perf_counter()
        # 1) 原始 DRAM 池（NPU 能直接读，GPU 侧也可以从这里分块 staging）
        t0 = time.perf_counter()
        self.pool = zero.Tensor(self.rt, (self.total_bytes,), np.uint8)
        self.pool_ptr = self.pool.ptr.value
        self.log("  pool alloc %.2f MB in %.2fs" % (
            self.total_bytes / 1e6, time.perf_counter() - t0))

        # 2) 从 checkpoint（+ LoRA 合并）把每段权重填进池里
        t0 = time.perf_counter()
        lora_hits, n_written = self._fill_pool_from_ckpt(self.ckpt, self.loras)
        self.pool_fill_time = time.perf_counter() - t0
        self.log("  pool filled in %.2fs (%d weights, lora_hits=%d)" % (
            self.pool_fill_time, n_written, lora_hits))

        if not with_graphs:
            # 只要池与权重索引（GPU 侧 staging 探针/加载器用），不打开 NPU 图。
            self.segs = [(s["name"], s["kind"], s["inames"]) for s in self.index["segments"]]
            self._seg_meta = {s["name"]: s for s in self.index["segments"]}
            self.load_time = time.perf_counter() - t_all
            return self

        # 3) 建图 + 指针绑定（不喂权重）
        # 68x120 自注意力的重段：in4_tr/in5_tr（同拓扑共用 1 图）与 out3/out45
        # （out4+out5 已融合为 out45）；每个初始化后在驱动里占约 1.45~1.75GB workspace。
        # 默认用完即关、下次 call 现建（约 0.3~0.5s），省 ~5GB+。
        t0 = time.perf_counter()
        if self.share_groups:
            self._setup_shared_groups()
        for seg in self.index["segments"]:
            name = seg["name"]
            bindings = {w["name"]: self.pool_ptr + int(w["offset"]) for w in seg["weights"]}
            path = os.path.join(os.path.dirname(self.index_path), seg["blob"])
            self._meta[name] = (path, bindings)
            if self._is_heavy_seg(seg):
                self._heavy[name] = True
            if name in self._seg_group:
                # 同拓扑成员共用同一条已初始化图 + scratch 权重区（见 _setup_shared_groups）
                continue
            if self.keep_heavy or name in self.keep_segs or not self._heavy.get(name, False):
                g = self._open_graph(name)
                self.nets[name] = g
            else:
                self.nets[name] = None
        for gid, grp in self._shared.items():
            want = (self.keep_heavy or self.keep_shared
                    or any(nm in self.keep_segs for nm in grp["members"]))
            if want:
                grp["graph"] = self._open_graph(grp["members"][0])
        if os.environ.get("NPUX_DYN_PREQUEUE", "1") != "0":
            # 预热常驻图的命令队列：驱动 queue 创建在进程内资源紧张时可能失败，
            # 初始化阶段一次性建好，避免执行中（尤其重图关闭后）再创建队列。
            for g in self.nets.values():
                if g is not None:
                    g._ensure_pipeline()
            for grp in self._shared.values():
                if grp.get("graph") is not None:
                    grp["graph"]._ensure_pipeline()
        self.graph_load_time = time.perf_counter() - t0
        n_res = (sum(1 for g in self.nets.values() if g is not None)
                 + sum(1 for grp in self._shared.values() if grp["graph"] is not None))
        n_lazy = (sum(1 for n, g in self.nets.items() if g is None)
                  + sum(1 for grp in self._shared.values() if grp["graph"] is None))
        self.log("  graphs loaded (%d resident, %d lazy, %d shared groups) in %.2fs" % (
            n_res, n_lazy, len(self._shared), self.graph_load_time))
        self.segs = [(s["name"], s["kind"], s["inames"]) for s in self.index["segments"]]
        self._seg_meta = {s["name"]: s for s in self.index["segments"]}
        self.load_time = time.perf_counter() - t_all
        return self

    def _fill_pool_from_ckpt(self, ckpt, loras=None):
        """把 checkpoint（+ LoRA 合并）的 UNet 权重按 index 布局写进已分配的 pool。

        两遍走：先只读元数据校验全部权重存在且 shape 相符（不匹配直接抛错，池内容
        保持原样），再逐张量读取/转换/写入。load() 与 refill_weights() 共用。
        返回 (lora_hits, n_written)。
        """
        with safe_open(ckpt, framework="pt") as f:
            scanned = SC.scan(f)
            scan = {s[0]: s for s in scanned}
            emit_map = {s[0]: bool(s[7]) for s in scanned}
            ls = None
            if loras:
                stems = [k[len(SC.PREFIX):-len(".weight")] for k in f.keys()
                         if k.startswith(SC.PREFIX) and k.endswith(".weight")]
                ls = LoraSet(loras, stems)
                self.log("  LoRA 命中权重 %d 个: %s" % (
                    len(ls), [(os.path.basename(p), s) for p, s in loras]))
            # 1) 元数据校验（不改池）
            keys = set(f.keys())
            entries = []
            missing = []
            bad_shapes = []
            for seg in self.index["segments"]:
                sg = scan.get(seg["name"])
                kind, pre = (sg[1], sg[2]) if sg is not None else (seg["kind"], "")
                for w in seg["weights"]:
                    full = w.get("ckpt") or _ckpt_param_key(kind, pre, w["name"])
                    if full not in keys:
                        missing.append(full)
                        continue
                    got = tuple(f.get_slice(full).get_shape())
                    if got != tuple(w["shape"]):
                        bad_shapes.append(f"{full}: {got} != {tuple(w['shape'])}")
                        continue
                    entries.append((seg, w, full))
            if missing or bad_shapes:
                raise ValueError(
                    f"checkpoint {os.path.basename(ckpt)} 与共享池拓扑不匹配："
                    f"缺 {len(missing)} 个权重、shape 不符 {len(bad_shapes)} 个"
                    + (f"；缺例: {missing[:3]}" if missing else "")
                    + (f"；shape 例: {bad_shapes[:3]}" if bad_shapes else "")
                )
            # 2) 写入池
            for seg, w, full in entries:
                rec = {
                    "segment": seg["name"],
                    "name": w["name"],
                    "offset": int(w["offset"]),
                    "nbytes": int(w["nbytes"]),
                    "shape": tuple(w["shape"]),
                }
                self.weight_index[full] = rec
                self.local_index[f"{seg['name']}/{w['name']}"] = rec
                base = f.get_tensor(full)
                if ls is not None and full.endswith(".weight"):
                    stem = full[len(SC.PREFIX):-len(".weight")]
                    if stem in ls.index:
                        delta = ls.delta(stem, tuple(base.shape))
                        arr = (base.float() + delta).to(torch.float16).numpy()
                    else:
                        arr = base.to(torch.float16).numpy()
                elif base.dtype == torch.float16:
                    arr = base.numpy()
                else:
                    arr = base.to(torch.float16).numpy()
                if arr.dtype != np.float16:
                    arr = arr.astype(np.float16)
                if self.transpose and arr.ndim == 4 and tuple(arr.shape[2:]) == (3, 3):
                    # 与 TemplateUNetRuntime(transpose=True) 同口径：UNet 空间转置等变，
                    # 输入 H/W 互换时 3x3 卷积核空间也要转置。
                    arr = np.ascontiguousarray(arr.transpose(0, 1, 3, 2))
                off = int(w["offset"])
                n = int(w["nbytes"])
                if arr.nbytes != n:
                    raise ValueError(f"{seg['name']}/{w['name']}: nbytes {arr.nbytes} != {n}")
                view = self.pool.array[off:off + n].view(np.float16).reshape(w["shape"])
                view[...] = arr
            if ls is not None:
                for lf, _s in ls.files:
                    try:
                        lf.__exit__(None, None, None)
                    except Exception:
                        pass
        self._emit_map = emit_map
        return (len(ls) if ls is not None else 0), len(entries)

    def refill_weights(self, ckpt, loras=None):
        """热切换 checkpoint：同拓扑权重原地重灌进已分配的共享池。

        池地址不变 → 已绑定到池的 NPU 图（zeGraphSetArgumentValue）与 GPU staging
        hooks 继续有效，不重新编译、不重建图；校验失败时池内容保持原样。
        """
        if self.pool is None or self.pool_ptr is None:
            raise RuntimeError("refill_weights: 共享池尚未分配（先调用 load()）")
        t0 = time.perf_counter()
        lora_hits, n_written = self._fill_pool_from_ckpt(ckpt, loras)
        self.ckpt = ckpt
        self.loras = loras
        self.pool_fill_time = time.perf_counter() - t0
        self.last_refill = {
            "ckpt": ckpt,
            "fill_s": round(self.pool_fill_time, 2),
            "n_weights": n_written,
            "lora_hits": lora_hits,
            "at": time.time(),
        }
        self.log("  pool refilled in %.2fs (%d weights, lora_hits=%d) ckpt=%s" % (
            self.pool_fill_time, n_written, lora_hits, os.path.basename(ckpt)))
        return self.last_refill

    # ---------------------------------------------------------------- 池权重视图
    def _weight_rec(self, key):
        rec = self.weight_index.get(key) or self.local_index.get(key)
        if rec is None and not key.startswith("model.diffusion_model."):
            rec = self.weight_index.get("model.diffusion_model." + key)
        if rec is None:
            raise KeyError(f"池内没有权重 {key!r}")
        return rec

    def weight_view(self, key):
        """返回池内权重的零拷贝 numpy 视图（f16，池内实际布局/方向）。

        key 可以是 checkpoint 参数全名（model.diffusion_model.xxx）或段内全名
        （<segment>/<local>，如 in1_res/weight）。注意池内 3x3 卷积核已按
        transpose=True 做了空间转置，GPU 侧同池取数时需要以同口径的输入方向计算。
        """
        if self.pool is None:
            raise RuntimeError("池尚未加载（先调用 load()）")
        rec = self._weight_rec(key)
        off, n = rec["offset"], rec["nbytes"]
        return self.pool.array[off:off + n].view(np.float16).reshape(rec["shape"])

    def weight_views(self, segment=None):
        """遍历池内权重视图：(checkpoint全名或段内全名, view)。"""
        for full, rec in self.weight_index.items():
            if segment is not None and rec["segment"] != segment:
                continue
            off, n = rec["offset"], rec["nbytes"]
            yield full, self.pool.array[off:off + n].view(np.float16).reshape(rec["shape"])

    def _setup_shared_groups(self):
        """找出同 blob/同形状/同名权重的重段（in4_tr/in5_tr），合用一个 graph + scratch。

        重绑 graph 权重指针已验证无效；但在已绑定的 host 内存里改字节有效。
        因此给一条图绑一块 42MB scratch 权重区，in4_tr / in5_tr 调用前把池内对应
        权重 memcpy 进 scratch，再用同一条已初始化图执行，省掉一次 1.45GB workspace
        的图重建（两个段权重布局完全相同）。
        """
        if self._shared:
            return
        buckets = {}
        for seg in self.index["segments"]:
            if not self._is_heavy_seg(seg):
                continue
            sig = (seg["kind"], tuple(seg["inames"]),
                   tuple((w["name"], tuple(w["shape"])) for w in seg["weights"]))
            buckets.setdefault(sig, []).append(seg)
        base_dir = os.path.dirname(self.index_path)
        for _sig, segs in buckets.items():
            if len(segs) < 2:
                continue
            base = segs[0]
            with open(os.path.join(base_dir, base["blob"]), "rb") as f:
                base_blob = f.read()
            base_norm = base_blob.replace(base["name"].encode(), b"\0" * len(base["name"]))
            members = [base]
            for s in segs[1:]:
                with open(os.path.join(base_dir, s["blob"]), "rb") as f:
                    other = f.read()
                # 同图编译产物只有内嵌的段名字符串不同（如 in4_tr / in5_tr 1 字节），
                # 归一化名字后再比较，确认拓扑/指令字节完全一致才合用。
                if (len(other) == len(base_blob)
                        and other.replace(s["name"].encode(), b"\0" * len(s["name"])) == base_norm):
                    members.append(s)
            del base_blob, base_norm
            if len(members) < 2:
                continue
            align = 256
            off = 0
            offsets = []
            for w in members[0]["weights"]:
                off = (off + align - 1) // align * align
                offsets.append(off)
                off += int(w["nbytes"])
            scratch = zero.Tensor(self.rt, (off,), np.uint8)
            bindings = {w["name"]: scratch.ptr.value + offsets[i]
                        for i, w in enumerate(members[0]["weights"])}
            names = [s["name"] for s in members]
            gid = names[0]
            grp = {
                "id": gid,
                "members": names,
                "path": os.path.join(base_dir, members[0]["blob"]),
                "bindings": bindings,
                "scratch": scratch,
                "offsets": offsets,
                "graph": None,
                "last": max(names, key=lambda n: self._order_idx.get(n, -1)),
                "seg_by_name": {s["name"]: s for s in members},
            }
            self._shared[gid] = grp
            for nm in names:
                self._seg_group[nm] = gid
            self.log("  shared topology group %s: %s -> 1 graph + %.1fMB scratch" % (
                gid, names, off / 1e6))

    def _fill_shared_scratch(self, name):
        gid = self._seg_group[name]
        grp = self._shared[gid]
        seg = grp["seg_by_name"][name]
        pool_arr = self.pool.array
        scratch_arr = grp["scratch"].array
        for w, soff in zip(seg["weights"], grp["offsets"]):
            poff = int(w["offset"])
            n = int(w["nbytes"])
            scratch_arr[soff:soff + n] = pool_arr[poff:poff + n]

    def _load_graph_file(self, path, bindings, inames):
        g = self.rt.load_file(path, bindings=bindings)
        unbound = [a.name for a in g.inputs
                   if a.name not in inames and a.name not in bindings]
        if unbound:
            g.close()
            raise RuntimeError(f"unbound graph inputs {unbound[:5]}")
        self._loads += 1
        return g

    @staticmethod
    def _is_heavy_seg(seg):
        # 68x120（8160 token）自注意力图：重段为 in4_tr/in5_tr（tr 640ch、2 层）与
        # out3/out45（up 段带 tr 且含 ctx）；用 kind + 输入名 + 参数个数/形状特征判定。
        if seg["kind"] not in ("tr", "up", "up3"):
            return False
        # tr 640ch、2 层（46 个参数）；up 段带 tr 且输入/输出含 640/960/1280/1920 通道组合
        if seg["kind"] == "up3" and "ctx" in seg["inames"]:
            return True
        if seg["kind"] == "tr" and len(seg["weights"]) == 46:
            return True
        if seg["kind"] == "up" and "ctx" in seg["inames"] and len(seg["weights"]) in (58, 60):
            return True
        return False

    def _graph_key(self, name):
        gid = self._seg_group.get(name)
        return ("g", gid) if gid is not None else ("s", name)

    def _graph_ready(self, name):
        gid = self._seg_group.get(name)
        if gid is not None:
            return self._shared[gid]["graph"] is not None
        return self.nets.get(name) is not None

    def _install_graph(self, name, g):
        gid = self._seg_group.get(name)
        if gid is not None:
            self._shared[gid]["graph"] = g
        else:
            self.nets[name] = g

    def _open_graph(self, name):
        gid = self._seg_group.get(name)
        if gid is not None:
            grp = self._shared[gid]
            seg = grp["seg_by_name"][name]
            return self._load_graph_file(grp["path"], grp["bindings"],
                                         set(seg["inames"]))
        path, bindings = self._meta[name]
        inames = set(next(s["inames"] for s in self.index["segments"] if s["name"] == name))
        return self._load_graph_file(path, bindings, inames)

    # ---------------------------------------------------------------- 预取/延迟释放
    def _prefetch_worker(self, name, res):
        try:
            res["graph"] = self._open_graph(name)
        except BaseException as e:  # noqa: BLE001 - 透传给主线程
            res["err"] = e

    def _start_prefetch(self, name):
        res = {}
        t = threading.Thread(target=self._prefetch_worker, args=(name, res),
                             daemon=True, name=f"npupf-{name}")
        self._prefetch = {"key": self._graph_key(name), "name": name,
                          "thread": t, "res": res}
        t.start()

    def _take_prefetch(self, name):
        pf = self._prefetch
        if pf is None or pf["key"] != self._graph_key(name):
            return False
        pf["thread"].join()
        self._prefetch = None
        err = pf["res"].get("err")
        g = pf["res"].get("graph")
        if err is not None:
            if g is not None:
                try:
                    g.close()
                except Exception:
                    pass
            raise err
        self._install_graph(name, g)
        return True

    def _cancel_prefetch(self):
        pf = self._prefetch
        if pf is None:
            return
        pf["thread"].join()
        self._prefetch = None
        g = pf["res"].get("graph")
        if g is not None:
            try:
                g.close()
            except Exception:
                pass

    def _maybe_prefetch(self, cur_name):
        """当前段为轻段时，提前建下一个重段图（只允许同时多驻留 1 个重图）。"""
        if not self.prefetch or self.prefetch_ahead <= 0:
            return
        if (self._prefetch is not None or self._pending_close is not None
                or self._closing_handle is not None):
            return
        if cur_name in self._heavy:
            return
        ci = self._order_idx.get(cur_name)
        if ci is None:
            return
        hi = min(len(self._order), ci + 1 + self.prefetch_ahead)
        for j in range(ci + 1, hi):
            nm = self._order[j]
            if nm not in self._heavy:
                continue
            if self._graph_ready(nm):
                return
            self._start_prefetch(nm)
            return

    def _start_pending_close(self):
        if self._pending_close is None:
            return
        net = self._pending_close
        self._pending_close = None
        if not self.overlap_close:
            net.close()
            return
        err = {}

        def worker():
            try:
                net.close()
            except BaseException as e:  # noqa: BLE001
                err["err"] = e

        t = threading.Thread(target=worker, daemon=True, name="npupf-close")
        t.start()
        self._closing_handle = (t, err)

    def _join_pending_close(self):
        h = self._closing_handle
        if h is None:
            return
        self._closing_handle = None
        t, err = h
        t.join()
        e = err.get("err")
        if e is not None:
            raise e

    def _next_is_light(self, name):
        idx = self._order_idx.get(name)
        if idx is None or idx + 1 >= len(self._order):
            return False
        return self._order[idx + 1] not in self._heavy

    def _finish_heavy_close(self, net, name):
        if self.overlap_close and self._next_is_light(name):
            self._pending_close = net
        else:
            net.close()

    # ---------------------------------------------------------------- 执行
    def call(self, name, **kw):
        self._start_pending_close()
        gid = self._seg_group.get(name)
        shared = gid is not None
        is_lazy = (self._heavy.get(name, False) and not self.keep_heavy
                   and name not in self.keep_segs)
        if shared:
            is_lazy = is_lazy and not self.keep_shared
        net = None
        try:
            if shared:
                grp = self._shared[gid]
                if grp["graph"] is None:
                    if not self._take_prefetch(name):
                        grp["graph"] = self._open_graph(name)
                net = grp["graph"]
                self._fill_shared_scratch(name)
            else:
                net = self.nets.get(name)
                if net is None:
                    if not self._take_prefetch(name):
                        net = self._open_graph(name)
                        self.nets[name] = net
                    else:
                        net = self.nets.get(name)
            names = {a.name for a in net.inputs}
            feeds = {}
            for k, v in kw.items():
                if k not in names:
                    continue
                if hasattr(v, "detach"):
                    v = v.detach().float().cpu().numpy()
                feeds[k] = np.ascontiguousarray(v, dtype=np.float32)
            out = next(iter(net.run(feeds).values()))
            return np.asarray(out, dtype=np.float32)
        finally:
            try:
                self._join_pending_close()
            finally:
                if is_lazy and net is not None:
                    if shared:
                        grp = self._shared[gid]
                        if name == grp["last"]:
                            grp["graph"] = None
                            self._finish_heavy_close(net, name)
                    else:
                        self.nets[name] = None
                        self._finish_heavy_close(net, name)

    def run_prefix(self, x, ctx, emb=None, stop_after="mid"):
        """只跑前半段，返回 (h, hs) 交给 GPU 接续剩余 output_blocks。

        stop_after:
          * "mid"  — 跑 conv_in → input 段 → mid，GPU 从 output_blocks.0 接续；
          * "out0" / "out1" ... — 继续跑若干 output 段，GPU 从对应 output_blocks.k 接续。
        h / hs 都是 numpy f32，空间已转置并 pad8，与 NPU 全图内部激活同口径；
        hs 是剩余 skip 列表（原始顺序，GPU 仍从末尾 pop），与 ComfyUI UNetModel 一致。
        """
        if emb is None:
            raise ValueError("emb is required")
        self._maybe_prefetch("conv_in")
        hh = self.call("conv_in", x=x)
        hs = [hh]
        for name, kind, _inames in self.segs:
            if kind == "conv_in" or kind in ("mid", "up", "up3", "out"):
                continue
            self._maybe_prefetch(name)
            if kind == "res":
                hh = self.call(name, x=hh, emb=emb)
            elif kind == "tr":
                hh = self.call(name, x=hh, ctx=ctx)
            else:
                hh = self.call(name, x=hh)
            if self._emit(name):
                hs.append(hh)
        self._maybe_prefetch("mid")
        hh = self.call("mid", x=hh, emb=emb, ctx=ctx)
        if stop_after == "mid":
            self._cancel_prefetch()
            return hh, hs

        skips = list(reversed(hs))
        skip_pos = 0
        found = False
        for nm, kind, inames in self.segs:
            if kind not in ("up", "up3"):
                continue
            self._maybe_prefetch(nm)
            if kind == "up":
                hh = self.call(nm, x=hh, skip=skips[skip_pos], emb=emb, ctx=ctx)
                skip_pos += 1
            else:
                n = int(self._seg_meta[nm].get("skip_count",
                                              sum(1 for i in inames if i.startswith("skip"))))
                kwargs = {"x": hh, "emb": emb, "ctx": ctx}
                for j in range(n):
                    kwargs[f"skip{j}"] = skips[skip_pos + j]
                skip_pos += n
                hh = self.call(nm, **kwargs)
            if nm == stop_after:
                found = True
                break
        if not found:
            raise ValueError(f"run_prefix: 未找到 stop_after={stop_after!r}")
        # prefix 到此结束，不再跑后续重图；若预取线程已启动，收掉避免占着图/线程
        self._cancel_prefetch()
        remaining = list(reversed(skips[skip_pos:]))
        return hh, remaining

    def run_prefix_mid(self, x, ctx, emb=None):
        """兼容旧调用：跑到 mid 为止。"""
        return self.run_prefix(x, ctx, emb=emb, stop_after="mid")

    def run(self, x, t, ctx, emb=None):
        """跑完整条 UNet 一次；x/ctx 可为 numpy 或 torch，返回 numpy f32。"""
        if emb is None:
            raise ValueError("emb is required")
        self._maybe_prefetch("conv_in")
        hh = self.call("conv_in", x=x)
        hs = [hh]
        for name, kind, _inames in self.segs:
            if kind == "conv_in" or kind in ("mid", "up", "up3", "out"):
                continue
            self._maybe_prefetch(name)
            if kind == "res":
                hh = self.call(name, x=hh, emb=emb)
            elif kind == "tr":
                hh = self.call(name, x=hh, ctx=ctx)
            else:
                hh = self.call(name, x=hh)
            if self._emit(name):
                hs.append(hh)
        self._maybe_prefetch("mid")
        hh = self.call("mid", x=hh, emb=emb, ctx=ctx)
        skips = list(reversed(hs))
        skip_pos = 0
        for nm, kind, inames in self.segs:
            if kind not in ("up", "up3"):
                continue
            self._maybe_prefetch(nm)
            if kind == "up":
                hh = self.call(nm, x=hh, skip=skips[skip_pos], emb=emb, ctx=ctx)
                skip_pos += 1
            else:
                n = int(self._seg_meta[nm].get("skip_count",
                                              sum(1 for i in inames if i.startswith("skip"))))
                kwargs = {"x": hh, "emb": emb, "ctx": ctx}
                for j in range(n):
                    kwargs[f"skip{j}"] = skips[skip_pos + j]
                skip_pos += n
                hh = self.call(nm, **kwargs)
        self._maybe_prefetch("out")
        return self.call("out", x=hh)

    def _emit(self, name: str) -> bool:
        return self._emit_map[name]

    def close(self):
        self._cancel_prefetch()
        try:
            self._join_pending_close()
        except Exception:
            pass
        if self._pending_close is not None:
            try:
                self._pending_close.close()
            except Exception:
                pass
            self._pending_close = None
        for grp in self._shared.values():
            g = grp.get("graph")
            if g is not None:
                try:
                    g.close()
                except Exception:
                    pass
                grp["graph"] = None
            sc = grp.get("scratch")
            if sc is not None:
                try:
                    sc.free(self.rt)
                except Exception:
                    pass
                grp["scratch"] = None
        for net in self.nets.values():
            if net is None:
                continue
            try:
                net.close()
            except Exception:
                pass
        self.nets.clear()
        if self.pool is not None:
            self.pool.free(self.rt)
            self.pool = None
            self.pool_ptr = None