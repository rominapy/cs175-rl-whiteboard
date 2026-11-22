"""Export episode snapshots as a GIF and a self-contained HTML step viewer."""

import argparse
import base64
import html
import io
import json
from numbers import Integral
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

from .renderer import render_diagram


def snapshots_from_actions(actions):
    """Replay abstract rule-based actions, including an empty initial snapshot.

    This replays drawing commands only, not environment validity or rewards.
    Snapshots use integer-key/value pairs so JSON round trips preserve labels.
    """
    positions, edges = {}, []

    def snapshot():
        return {
            "positions": [[key, list(point)] for key, point in positions.items()],
            "edges": [list(edge) for edge in edges],
        }

    snapshots = [snapshot()]
    for action in actions:
        if action["type"] == "place_node":
            key = action["node"]
            if key in positions:
                raise ValueError("A node cannot be placed twice")
            positions[key] = tuple(action["position"])
        elif action["type"] == "connect_nodes":
            source, target = action["source"], action["target"]
            if source not in positions or target not in positions:
                raise ValueError("Connections must reference previously placed nodes")
            edges.append((source, target))
        else:
            raise ValueError(f"Unknown drawing action: {action['type']}")
        snapshots.append(snapshot())
    return snapshots


def export_playback(
    snapshots,
    output_stem,
    obstacles=(),
    *,
    grid_size=8,
    title="Diagram playback",
    frame_duration_ms=700,
):
    """Write .gif and .html files; no browser, server, or GUI is launched.

    Every snapshot is retained in the viewer, including unchanged invalid-action
    frames. Callers provide snapshots in temporal order; this does not rerun a
    policy. Rendering validation is the same as for render_diagram.
    """
    snapshots = list(snapshots)
    obstacles = list(obstacles)
    if not snapshots:
        raise ValueError("At least one snapshot is required")
    if (
        isinstance(frame_duration_ms, bool)
        or not isinstance(frame_duration_ms, Integral)
        or frame_duration_ms < 20
    ):
        raise ValueError("Frame duration must be an integer of at least 20 ms")
    frames, encoded = [], []
    for index, snapshot in enumerate(snapshots):
        pairs = snapshot["positions"]
        positions = dict(pairs)
        if len(positions) != len(pairs):
            raise ValueError("Duplicate node labels in snapshot")
        fig = render_diagram(
            positions,
            snapshot["edges"],
            obstacles,
            grid_size=grid_size,
            title=f"Step {index} / {len(snapshots) - 1}",
        )
        try:
            with io.BytesIO() as buffer:
                fig.savefig(buffer, format="png", dpi=90)
                data = buffer.getvalue()
            encoded.append(base64.b64encode(data).decode("ascii"))
            with Image.open(io.BytesIO(data)) as image:
                frames.append(image.convert("RGB"))
        finally:
            plt.close(fig)
    stem = Path(output_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    gif_path = Path(str(stem) + ".gif")
    html_path = Path(str(stem) + ".html")
    durations = [frame_duration_ms] * len(frames)
    durations[-1] *= 2
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        disposal=2,
    )
    payload = json.dumps(encoded)
    document = (
        _VIEWER.replace("__TITLE__", html.escape(str(title)))
        .replace("__FRAMES__", payload)
        .replace("__DURATION__", str(frame_duration_ms))
    )
    html_path.write_text(document, encoding="utf-8")
    return {"gif": gif_path, "html": html_path, "frame_count": len(frames)}


_VIEWER = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
body{font:16px system-ui;background:#f1f5f9;color:#172554;margin:0;padding:24px}
main{max-width:720px;margin:auto}h1{font-size:24px}img{width:100%;display:block;background:white;border-radius:12px}
.controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:16px 0}
button,select{font:inherit;padding:9px;border:1px solid #94a3b8;border-radius:6px;background:white;color:#172554}
button:disabled{opacity:.4}input{width:100%}p{color:#475569}
</style><main><h1>__TITLE__</h1>
<img id="frame" alt="Diagram snapshot">
<div class="controls"><button id="previous" aria-label="Previous step">Previous</button>
<button id="play">Play</button><button id="next" aria-label="Next step">Next</button>
<label>Speed <select id="speed"><option value="2">0.5x</option><option value="1" selected>1x</option><option value="0.5">2x</option></select></label>
<output id="status" aria-live="polite"></output></div>
<label for="step">Drawing step</label><input id="step" type="range" min="0" value="0" step="1">
<p>Step 0 is the initial board. Use Previous / Next or the slider to inspect each action. Left/right arrow keys step; space plays or pauses. Playback stops at the last step.</p>
</main><script>
const frames=__FRAMES__, baseDuration=__DURATION__;
const picture=document.getElementById('frame'), slider=document.getElementById('step'), status=document.getElementById('status');
const previous=document.getElementById('previous'), next=document.getElementById('next'), play=document.getElementById('play'), speed=document.getElementById('speed');
let index=0,timer=null;
slider.max=frames.length-1;
function pause(){clearInterval(timer);timer=null;play.textContent='Play';}
function show(value){index=Math.max(0,Math.min(frames.length-1,value));picture.src='data:image/png;base64,'+frames[index];picture.alt='Diagram at step '+index;slider.value=index;status.textContent='Step '+index+' / '+(frames.length-1);previous.disabled=index===0;next.disabled=index===frames.length-1;play.disabled=frames.length===1;}
function start(){if(index===frames.length-1)show(0);play.textContent='Pause';timer=setInterval(()=>{show(index+1);if(index===frames.length-1)pause();},baseDuration*Number(speed.value));}
previous.onclick=()=>{pause();show(index-1);};next.onclick=()=>{pause();show(index+1);};
play.onclick=()=>{if(timer)pause();else start();};slider.oninput=()=>{pause();show(Number(slider.value));};
speed.onchange=()=>{if(timer){pause();start();}};
document.addEventListener('keydown',event=>{if(['INPUT','SELECT','BUTTON'].includes(event.target.tagName))return;if(event.key==='ArrowRight'){event.preventDefault();next.click();}if(event.key==='ArrowLeft'){event.preventDefault();previous.click();}if(event.code==='Space'){event.preventDefault();play.click();}});
show(0);
</script></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", default="results/random/report.json")
    parser.add_argument("--case", help="Case ID; defaults to the first matching record")
    parser.add_argument("--seed", type=int, help="Optional random-episode seed")
    parser.add_argument(
        "--output", default="results/playback/episode", help="Output filename stem"
    )
    parser.add_argument(
        "--duration", type=int, default=700, help="Milliseconds per frame"
    )
    args = parser.parse_args()
    report = json.loads(Path(args.report).read_text())
    records = report.get("episodes", report.get("cases", []))
    record = next(
        (
            r
            for r in records
            if (args.case is None or r["id"] == args.case)
            and (args.seed is None or r.get("seed") == args.seed)
        ),
        None,
    )
    if record is None:
        parser.error("No matching episode or case in report")
    if "obstacles" not in record:
        parser.error(
            "Report lacks obstacle metadata; regenerate it using the latest baseline CLI"
        )
    snapshots = record.get("snapshots")
    if snapshots is None:
        snapshots = snapshots_from_actions(record["actions"])
    result = export_playback(
        snapshots,
        args.output,
        record["obstacles"],
        grid_size=record.get("grid_size", 8),
        title=f"Drawing: {record['id']}",
        frame_duration_ms=args.duration,
    )
    print(f"Saved {result['frame_count']} frames: {result['gif']} and {result['html']}")


if __name__ == "__main__":
    main()
