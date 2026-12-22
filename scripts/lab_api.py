"""Bounded, per-tab lab sessions. Called under DesktopHandler.lab_lock."""
from collections import OrderedDict
from secrets import token_hex

from scripts.dual_lab import Lab, DEFAULT


def prepare(msg):
    layout = msg.get("layout_mm")
    if (msg["action"] == "plan") != (layout is not None):
        raise ValueError("layout")
    return Lab(msg.get("key", DEFAULT), layout)


def action(server, msg, prepared=None):
    if not isinstance(msg, dict) or msg.get("action") not in ("start","plan","tick","next"):
        raise ValueError("action")
    if not hasattr(server, "labs"):
        server.labs = OrderedDict()
    sessions = server.labs
    token = msg.get("token")
    if msg["action"] in ("start", "plan"):
        lab = prepared if prepared is not None else prepare(msg)
        if token in sessions:
            del sessions[token]
        if len(sessions) >= 6:
            sessions.popitem(last=False)
        token = token_hex(16)
        sessions[token] = lab
        p = lab.plan
        extra = dict(plan={k:v for k,v in p.items() if k not in ("steps","root","trace_hash")},
                     targets=lab.targets.tolist(), stages=[[i,n] for i,n,m in lab.timeline],
                     key=lab.key, root=p["root"])
        frames = [lab.frame(lab.timeline[0][0], "start")]
    else:
        if token not in sessions or sessions[token].revision != msg.get("revision"):
            raise LookupError("revision")
        lab = sessions[token]
        sessions.move_to_end(token)
        frames = lab.step(chunk=msg["action"] == "tick")
        extra = {}
    from scripts.lab_display import attach_arms
    attach_arms(lab, frames)
    return dict(token=token, revision=lab.revision, frames=frames, index=lab.index,
                history=lab.history.copy(), done=lab.done, result=lab.result, **extra)

