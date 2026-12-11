"""Run a model on the curling benchmark through an OpenAI-compatible endpoint and score it.

Tasks: T4 (1 attempt), T5 (3 attempts, physics given), T5H (3 attempts, friction and curl hidden),
FWD (T1-T3). Each T5 attempt starts from INITIAL; after a miss the model gets the outcome as text
(stone positions, team, and the error to the goal) plus the outcome image.

Usage: python -I curling_eval.py --bench data/bench --split test --tasks T4,T5,T5H,FWD
           --base-url http://127.0.0.1:18080/v1 --model NAME --out outputs/eval/NAME.jsonl
           [--limit N] [--workers 16] [--max-tokens 4096] [--extra '{"...": ...}']
"""
import argparse
import base64
import io
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_score as B   # noqa: E402
import build_bench as BB  # noqa: E402
import curlsim as cs      # noqa: E402
import render             # noqa: E402

ARGS = None
CAUSAL_PROMPT = ("In the reasoning segment, first identify stone positions, the aiming line, and the likely ordered "
                 "contacts; then consider the curl from the stone's turn and the ice friction; finally use those "
                 "physical laws to calibrate the numeric prediction or delivery. Keep reasoning within 1024 tokens "
                 "inside <think>...</think>, then output only the requested <answer>...</answer> block.")


def image_part(path):
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}


def png_part(img_bytes):
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(img_bytes).decode()}}


def chat(messages):
    body = {"model": ARGS.model, "messages": messages, "max_tokens": ARGS.max_tokens, "temperature": 0.0}
    body.update(json.loads(ARGS.extra or "{}"))
    req = urllib.request.Request(ARGS.base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer local"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                out = json.loads(r.read())
            msg = out["choices"][0]["message"]
            return msg.get("content") or "", msg.get("reasoning_content") or msg.get("reasoning") or "", out.get("usage", {})
        except Exception as e:  # noqa: BLE001 - retried, then recorded
            err = repr(e)
            time.sleep(10 * (attempt + 1))
    return "", "", {"error": err}


def outcome_png(label, result):
    """GOAL | latest outcome, side by side (one image, as InverseR's feedback pair)."""
    tmp = Path(ARGS.out).with_suffix(".tmp_render")
    tmp.mkdir(exist_ok=True)
    png = tmp / f"{label['scene_id']}-{time.time_ns()}.png"
    render.render(BB.local_labels(result["outcome"]), png, "OUTCOME of your last delivery | numbers are local")
    return png


def pair(goal_path, outcome_path):
    from PIL import Image
    a, b = Image.open(goal_path).convert("RGB"), Image.open(outcome_path).convert("RGB")
    both = Image.new("RGB", (a.width + b.width, max(a.height, b.height)), (255, 255, 255))
    both.paste(a, (0, 0))
    both.paste(b, (a.width, 0))
    buf = io.BytesIO()
    both.save(buf, format="PNG")
    return buf.getvalue()


def observation(k, res):
    return json.dumps({"ordinal": k, "success": res["success"], "failure": res.get("failure") or (
        "position" if np.isfinite(res.get("error_m", np.inf)) else "in_play_count"),
        "error_to_goal_m": round(res["error_m"], 3) if np.isfinite(res.get("error_m", np.inf)) else None,
        "first_contact": res.get("first_contact") if (res.get("first_contact") or -1) > 0 else None},
        separators=(",", ":"))


def messages_for(text, images):
    return [{"role": "system", "content": CAUSAL_PROMPT},
            {"role": "user", "content": [*images, {"type": "text", "text": text}]}]


def goal_episode(task, scene, label):
    """T4: one request. T5/T5H: each attempt is a fresh request with the earlier attempts' observations
    and the latest outcome next to the GOAL (InverseR's T5 protocol)."""
    split_dir = Path(ARGS.bench) / ARGS.split / "public"
    hidden = task == "T5H"
    g = next(x for x in scene["goals"] if x["task_id"] == {"T4": "T4_visual_inverse", "T5": "T5_interactive_adaptation",
                                                            "T5H": "T5_hidden_ice"}[task])
    goal = label["hidden"]["goal"] if hidden else label["goal"]
    prm = B.physics(label, hidden)
    init_img, goal_img = image_part(split_dir / g["initial_image"]), image_part(split_dir / g["goal_image"])
    text, second, history, tries = g["prompt"] + "\nThe images in order are INITIAL and GOAL.", goal_img, [], []
    for k in range(1, g["max_attempts"] + 1):
        reply, reasoning, usage = chat(messages_for(text, [init_img, second]))
        res = B.attempt(label, reply, prm, goal)
        tries.append({"text": reply, "reasoning_chars": len(reasoning), "usage": usage,
                      **{k2: v for k2, v in res.items() if k2 != "outcome"}})
        if res["success"] or k == g["max_attempts"]:
            break
        history.append(observation(k, res))
        text = (g["prompt"] + "\nAttempt observations in order:\n" + "\n".join(history) +
                "\nImages: INITIAL; GOAL (left) and the latest outcome (right).")
        if res.get("outcome") is not None:
            png = outcome_png(label, res)
            second = png_part(pair(split_dir / g["goal_image"], png))
            png.unlink()
        else:
            second = goal_img
    return {"task": task, "scene_id": label["scene_id"], "family": label["family"],
            "success": any(t["success"] for t in tries), "attempts": tries}


def forward_episode(scene, label):
    split_dir = Path(ARGS.bench) / ARGS.split / "public"
    f = scene["forward"]
    text, reasoning, usage = chat(messages_for(f["prompt"], [image_part(split_dir / f["image"])]))
    return {"task": "FWD", "scene_id": label["scene_id"], "family": label["family"], "text": text,
            "reasoning_chars": len(reasoning), "usage": usage, **B.forward_scores(text, label)}


def run(job):
    task, scene, label = job
    try:
        return forward_episode(scene, label) if task == "FWD" else goal_episode(task, scene, label)
    except Exception as e:  # noqa: BLE001 - recorded per episode
        return {"task": task, "scene_id": label["scene_id"], "family": label["family"], "error": repr(e), "success": False}


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    for k, v in (("--bench", "data/bench"), ("--split", "test"), ("--tasks", "T4,T5,T5H,FWD"), ("--base-url", None),
                 ("--model", None), ("--out", None), ("--extra", None)):
        ap.add_argument(k, default=v)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ARGS = ap.parse_args()
    root = Path(ARGS.bench) / ARGS.split
    scenes = [json.loads(x) for x in (root / "public" / "scenes.jsonl").read_text().splitlines()]
    labels = [json.loads(x) for x in (root / "private" / "labels.jsonl").read_text().splitlines()]
    order = np.random.default_rng(42).permutation(len(scenes))[: ARGS.limit or len(scenes)]
    jobs = [(t, scenes[i], labels[i]) for t in ARGS.tasks.split(",") for i in order
            if t != "T5H" or "hidden" in labels[i]]
    out = Path(ARGS.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["task"], r["scene_id"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    jobs = [j for j in jobs if (j[0], j[2]["scene_id"]) not in done]
    with ThreadPoolExecutor(ARGS.workers) as ex, out.open("a") as fh:
        for r in ex.map(run, jobs):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    summ = {}
    for t in ARGS.tasks.split(","):
        rs = [r for r in rows if r["task"] == t]
        if not rs:
            continue
        key = "S_total" if t == "FWD" else "success"
        summ[t] = {"n": len(rs), key: round(float(np.mean([r.get(key, 0.0) for r in rs])), 4),
                   "by_family": {f: round(float(np.mean([r.get(key, 0.0) for r in rs if r["family"] == f])), 4)
                                 for f in sorted({r["family"] for r in rs})},
                   "errors": sum("error" in r for r in rs)}
    out.with_suffix(".summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
