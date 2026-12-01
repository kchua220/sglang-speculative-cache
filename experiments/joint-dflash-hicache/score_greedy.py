"""Score first greedy divergences using a serial BF16 target-only reference."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from run import ROOT, digest, http, stop_group, wait_ready, write_json
from validate_policy import read_json


def score(port, prefix, control_id, variant_id):
    response = json.loads(
        http(
            port,
            "generate",
            data={
                "input_ids": [*prefix, control_id],
                "sampling_params": {"temperature": 0, "max_new_tokens": 0},
                "return_logprob": True,
                # The first reported input position has no predecessor score.
                "logprob_start_len": len(prefix) - 1,
                "top_logprobs_num": 1,
                "token_ids_logprob": [control_id, variant_id],
            },
            timeout=120,
        )
    )
    meta = response["meta_info"]
    if meta["input_token_logprobs"][-1][1] != control_id:
        raise ValueError("Reference score is not aligned to the divergent token")
    top, top_id, _ = meta["input_top_logprobs"][-1][0]
    candidates = {i: p for p, i, _ in meta["input_token_ids_logprobs"][-1]}
    return {
        "reference_top_id": top_id,
        "reference_top_logprob": top,
        "control_gap_nats": top - candidates[control_id],
        "variant_gap_nats": top - candidates[variant_id],
    }


def read_probes(root):
    manifest = read_json(root / "manifest.json")
    validation = read_json(root / "validation.json")
    control = next(c for c in manifest["cells"] if c["variant"] == "dynamic-hicache")
    control_path = root / control["name"]
    archived = Path(control["fixture"]["path"])
    fixture_path = next(
        (
            path
            for path in (
                root / archived.name,
                root.parent / archived.parent.name / archived.name,
            )
            if path.is_file()
        ),
        archived,
    )
    if digest(fixture_path) != control["fixture"]["sha256"]:
        raise ValueError(f"Fixture differs from the manifest: {fixture_path}")
    fixture = [json.loads(line) for line in fixture_path.read_text().splitlines()]
    probes = []
    for kind in ("isolated", "pressure"):
        reference_outputs = read_json(control_path / f"greedy-{kind}.json")
        for variant, result in validation.items():
            for mismatch in result["greedy"][kind]["first_divergences"]:
                row, token = mismatch["row"], mismatch["token"]
                prefix = [*fixture[row]["input_ids"], *reference_outputs[row][:token]]
                probes.append((kind, variant, prefix, mismatch))
    backend = read_json(control_path / "server-info.json")["attention_backend"]
    return manifest["target"]["path"], backend, control["cap"], probes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaigns", type=Path, nargs="+")
    parser.add_argument("--port", type=int, default=30001)
    args = parser.parse_args()
    root = args.campaigns[0]
    campaigns = {path: read_probes(path) for path in args.campaigns}
    target, backend, _, _ = campaigns[root]
    if any(
        (model, attn) != (target, backend) for model, attn, _, _ in campaigns.values()
    ):
        raise ValueError("Campaigns must use the same target and attention backend")
    if not any(probes for _, _, _, probes in campaigns.values()):
        print("No first divergences to score")
        return

    launch = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        target,
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "bfloat16",
        "--attention-backend",
        backend,
        "--tp-size",
        "1",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--disable-radix-cache",
        "--disable-cuda-graph",
        "--disable-prefill-cuda-graph",
        "--max-total-tokens",
        str(max(cap for _, _, cap, _ in campaigns.values())),
    ]
    write_json(root / "reference-launch.json", launch)
    env = os.environ | {"PYTHONPATH": str(ROOT / "python"), "HF_HUB_OFFLINE": "1"}
    started = time.monotonic()
    with (root / "reference-server.log").open("w") as log:
        server = subprocess.Popen(
            launch,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=ROOT,
            start_new_session=True,
        )
        try:
            wait_ready(args.port, server, 600)
            scored = {}
            for path, (_, _, _, probes) in campaigns.items():
                with (path / "reference-scores.jsonl").open("w") as out:
                    for kind, variant, prefix, mismatch in probes:
                        ids = (mismatch["control_id"], mismatch["variant_id"])
                        key = (tuple(prefix), *ids)
                        if key not in scored:
                            scored[key] = score(args.port, prefix, *ids)
                        out.write(
                            json.dumps(
                                {
                                    "probe": kind,
                                    "variant": variant,
                                    **mismatch,
                                    **scored[key],
                                }
                            )
                            + "\n"
                        )
                        out.flush()
                print(f"{path.name}: scored {len(probes)} divergences")
        finally:
            stop_group(server)
            write_json(
                root / "reference-status.json",
                {"wall_seconds": time.monotonic() - started},
            )


if __name__ == "__main__":
    main()
