"""Can this GPU run and train SmolVLA and ACT with TWO 240x320 cameras? Size, speed and memory on dummy data.

  memgate run 4500 -- env -u PYTHONPATH uv run --project tools/lerobot_check --offline python scripts/two_camera_probe.py

SmolVLA is built as tools/kaggle_smolvla.py trains `frozen_100` (lerobot/smolvla_base from the local cache, vision-language
model frozen, action expert trained, no AMP, weights in their loaded dtypes: nearly all bfloat16),
real cameras on camera1 and camera2. Two padding
variants: `smolvla-pad2` keeps the project's `empty_cameras=2` flag (4 images reach the vision encoder), `smolvla-pad0` drops
the empty ones (2 images). ACT is built as tools/colab_train.py trains it, with both cameras at 240x320.

Inference time is one action chunk: preprocessor, predict_action_chunk, postprocessor. A training step is forward, backward,
gradient clip and optimizer step, as in LeRobot 0.7.0's update_policy. NOT included: data loading, video decode, image
augmentation, checkpoint saving, the simulator. An out-of-memory batch size is a result; any other error exits 1.
Writes results.json and table.txt to a new runs/<UTC stamp>-two-camera-probe/ folder. No network."""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[1]
SENTENCE = "Put the green cube in the left tray."
CAMERAS = ("observation.images.front", "observation.images.wrist")
HEIGHT, WIDTH = 240, 320
VARIANTS = ("act", "smolvla-pad2", "smolvla-pad0")
MIB = 1024 * 1024


def gpu_state() -> dict:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,temperature.gpu,clocks.sm", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()[0]
    used, temperature, clock = (int(value) for value in out.split(","))
    return {"used_mib": used, "temperature_c": temperature, "sm_clock_mhz": clock}


def wait_for_gpu(limit_mib: int = 500, timeout_s: int = 480) -> dict:
    deadline = time.monotonic() + timeout_s
    while True:
        state = gpu_state()
        if state["used_mib"] <= limit_mib:
            return state
        if time.monotonic() > deadline:
            raise SystemExit(f"FAIL: the GPU still has {state['used_mib']} MiB in use after {timeout_s} s")
        print(f"waiting: {state['used_mib']} MiB in use on the GPU", flush=True)
        time.sleep(15)


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def is_oom(torch, error: BaseException) -> bool:
    return isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower()


def release(torch) -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def memory(torch) -> dict:
    free, total = torch.cuda.mem_get_info()
    return {
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / MIB),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / MIB),
        # whole device just after the work: also counts the CUDA context and the desktop
        "device_used_mib": round((total - free) / MIB),
    }


def build(torch, variant: str):
    """The policy, its processors, and a function making one raw (unbatched or batched) observation."""
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    state = PolicyFeature(type=FeatureType.STATE, shape=(6,))
    stats = {"observation.state": {"mean": torch.zeros(6), "std": torch.ones(6)},
             "action": {"mean": torch.zeros(6), "std": torch.ones(6)}}
    if variant == "act":
        cameras = CAMERAS
        weights = Path(torch.hub.get_dir()) / "checkpoints" / "resnet18-f37072fd.pth"
        if not weights.is_file():
            raise SystemExit(f"FAIL: {weights} is not cached and this probe does not download")
        cfg = PreTrainedConfig.get_choice_class("act")(
            device="cuda",
            input_features={"observation.state": state,
                            **{key: PolicyFeature(type=FeatureType.VISUAL, shape=(3, HEIGHT, WIDTH)) for key in cameras}},
            output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
        )
        policy = get_policy_class("act")(cfg)
        for key in cameras:
            stats[key] = {"mean": torch.full((3, 1, 1), 0.5), "std": torch.full((3, 1, 1), 0.25)}
    else:
        # the names the base model's rename map gives front and wrist
        cameras = ("observation.images.camera1", "observation.images.camera2")
        cfg = PreTrainedConfig.from_pretrained("lerobot/smolvla_base")
        cfg.device = "cuda"
        cfg.input_features = {
            "observation.state": state,
            **{f"observation.images.camera{i}": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256))
               for i in (1, 2, 3)},
        }
        cfg.empty_cameras = 2 if variant == "smolvla-pad2" else 0
        if not (cfg.freeze_vision_encoder and cfg.train_expert_only and cfg.train_state_proj):
            raise SystemExit("FAIL: the base config is not the project's frozen setting")
        policy = get_policy_class("smolvla").from_pretrained("lerobot/smolvla_base", config=cfg)
    policy.to("cuda")
    pre, post = make_pre_post_processors(cfg, dataset_stats=stats)

    def observation(batch: int | None) -> dict:
        lead = () if batch is None else (batch,)
        obs = {key: torch.rand(*lead, 3, HEIGHT, WIDTH) for key in cameras}
        obs["observation.state"] = torch.randn(*lead, 6)
        obs["task"] = SENTENCE if batch is None else [SENTENCE] * batch
        return obs

    return cfg, policy, pre, post, observation


def hook_vision(variant: str, policy, seen: list) -> list:
    """Record the shape of every image tensor that reaches the vision model (and, for SmolVLA, tokens per image)."""
    def inputs(_module, args, kwargs):
        tensor = args[0] if args else kwargs["pixel_values"]
        seen.append({"input": list(tensor.shape)})

    if variant == "act":
        return [policy.model.backbone.register_forward_pre_hook(inputs, with_kwargs=True)]
    vlm = policy.model.vlm_with_expert.get_vlm_model()

    def tokens(_module, _args, output):
        seen[-1]["tokens"] = output.shape[1]

    return [vlm.vision_model.register_forward_pre_hook(inputs, with_kwargs=True),
            vlm.connector.register_forward_hook(tokens)]


def measure_inference(torch, variant, policy, pre, post, observation, warmup: int, calls: int) -> dict:
    policy.eval()
    seen: list = []
    handles = hook_vision(variant, policy, seen)
    policy.reset()
    with torch.no_grad():
        chunk = post(policy.predict_action_chunk(pre(observation(None))))
    for handle in handles:
        handle.remove()
    vision = {"calls_per_chunk": len(seen), "input_shapes": [item["input"] for item in seen],
              "tokens_per_image": sorted({item["tokens"] for item in seen if "tokens" in item})}
    release(torch)
    times = []
    for index in range(warmup + calls):
        raw = observation(None)
        policy.reset()
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            action = post(policy.predict_action_chunk(pre(raw))).cpu()
        torch.cuda.synchronize()
        if index >= warmup:
            times.append(time.perf_counter() - start)
    if not torch.isfinite(action).all():
        raise RuntimeError("the predicted chunk has non-finite values")
    return {"status": "ok", "calls": calls, "warmup": warmup, "chunk_shape": list(chunk.shape),
            "p50_ms": round(percentile(times, 0.5) * 1000, 1), "p95_ms": round(percentile(times, 0.95) * 1000, 1),
            "times_ms": [round(value * 1000, 1) for value in times], "vision": vision, **memory(torch)}


def measure_training(torch, cfg, policy, pre, observation, batch: int, warmup: int, steps: int) -> dict:
    preset = cfg.get_optimizer_preset()
    policy.train()
    policy.zero_grad(set_to_none=True)
    release(torch)
    optimizer = processed = loss = None
    times: list[float] = []
    out_of_memory = None
    try:
        optimizer = preset.build(policy.get_optim_params())
        raw = observation(batch)
        raw["action"] = torch.randn(batch, cfg.chunk_size, 6)
        processed = pre(raw)
        processed["action_is_pad"] = torch.zeros(batch, cfg.chunk_size, dtype=torch.bool, device="cuda")
        for index in range(warmup + steps):
            torch.cuda.synchronize()
            start = time.perf_counter()
            loss, _ = policy(processed)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), preset.grad_clip_norm)
            optimizer.step()
            optimizer.zero_grad()
            torch.cuda.synchronize()
            if index >= warmup:
                times.append(time.perf_counter() - start)
        if not torch.isfinite(loss):
            raise RuntimeError(f"the loss is not finite at batch {batch}")
        result = {"status": "ok", "steps": steps, "warmup": warmup, "step_s": round(statistics.median(times), 4),
                  "step_s_max": round(max(times), 4), "samples_per_s": round(batch / statistics.median(times), 2),
                  **memory(torch)}
    except RuntimeError as error:
        if not is_oom(torch, error):
            raise
        out_of_memory = {"status": "out_of_memory", "steps_completed": len(times), "error": str(error)[:300],
                         **memory(torch)}
        result = out_of_memory
    # outside the except block, so the traceback no longer holds the tensors
    del optimizer, processed, loss
    policy.zero_grad(set_to_none=True)
    release(torch)
    return {"batch": batch, **result}


def run_variant(variant: str, args) -> int:
    import torch

    torch.manual_seed(0)
    if not torch.cuda.is_available():
        raise SystemExit("FAIL: CUDA is not available")
    row: dict = {"variant": variant, "gpu_before": gpu_state()}
    out = Path(args.child_out)

    def save():
        out.write_text(json.dumps(row, indent=2) + "\n")

    try:
        cfg, policy, pre, post, observation = build(torch, variant)
    except RuntimeError as error:
        if not is_oom(torch, error):
            raise
        row["load"] = {"status": "out_of_memory", "error": str(error)[:300]}
        save()
        return 0
    parameters = list(policy.parameters())
    by_dtype: dict[str, int] = {}
    for parameter in parameters:
        by_dtype[str(parameter.dtype)] = by_dtype.get(str(parameter.dtype), 0) + parameter.numel()
    row.update({
        "total_params": sum(p.numel() for p in parameters),
        "trainable_params": sum(p.numel() for p in parameters if p.requires_grad),
        "params_by_dtype": by_dtype,
        "chunk_size": cfg.chunk_size,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "weights_mib": round(torch.cuda.memory_allocated() / MIB),
    })
    try:
        row["inference"] = measure_inference(torch, variant, policy, pre, post, observation, args.warmup, args.calls)
    except RuntimeError as error:
        if not is_oom(torch, error):
            raise
        row["inference"] = {"status": "out_of_memory", "error": str(error)[:300]}
    save()
    print(f"{variant} inference: {row['inference'].get('status')} p50={row['inference'].get('p50_ms')} ms", flush=True)
    row["training"] = []
    for batch in args.batches:
        result = measure_training(torch, cfg, policy, pre, observation, batch, args.train_warmup, args.steps)
        row["training"].append(result)
        row["gpu_after"] = gpu_state()
        save()
        print(f"{variant} batch {batch}: {result['status']} step_s={result.get('step_s')} "
              f"peak_allocated_mib={result['peak_allocated_mib']}", flush=True)
    return 0


def table(results: dict) -> str:
    lines = [
        f"Two-camera probe on {results['gpu']}, dummy data, front and wrist at {HEIGHT}x{WIDTH}.",
        "Times exclude data loading, video decode, augmentation, checkpoint saving and the simulator.",
        "Memory in MiB: alloc = torch peak allocated, reserved = torch peak reserved, device = whole GPU after the work.",
        "",
    ]
    for row in results["variants"]:
        lines.append(f"{row['variant']}")
        if "total_params" not in row:
            lines.append(f"  not measured: {row.get('load', row.get('failure'))}")
            lines.append("")
            continue
        lines.append(f"  parameters: {row['total_params']:,} total, {row['trainable_params']:,} trainable")
        inference = row.get("inference", {})
        if inference.get("status") == "ok":
            vision = inference["vision"]
            shapes = sorted({"x".join(map(str, shape[1:])) for shape in vision["input_shapes"]})
            lines.append(f"  vision encoder: {vision['calls_per_chunk']} call(s) per chunk, input {', '.join(shapes)}"
                         + (f", {vision['tokens_per_image'][0]} tokens per image" if vision["tokens_per_image"] else ""))
            lines.append(f"  inference, chunk of {row['chunk_size']} ({inference['calls']} calls): "
                         f"p50 {inference['p50_ms']} ms, p95 {inference['p95_ms']} ms; alloc {inference['peak_allocated_mib']}, "
                         f"reserved {inference['peak_reserved_mib']}, device {inference['device_used_mib']}")
        else:
            lines.append(f"  inference: {inference.get('status', 'not measured')}")
        lines.append("  batch  status         step_s (median)  step_s (max)  samples/s  alloc  reserved  device")
        for item in row.get("training", []):
            ok = item["status"] == "ok"
            lines.append(
                f"  {item['batch']:>5}  {item['status']:<13}  {item['step_s'] if ok else '-':>15}  "
                f"{item['step_s_max'] if ok else '-':>12}  {item['samples_per_s'] if ok else '-':>9}  "
                f"{item['peak_allocated_mib']:>5}  {item['peak_reserved_mib']:>8}  {item['device_used_mib']:>6}")
        if "failure" in row:
            lines.append(f"  FAILED: {row['failure']}")
        lines.append("")
    lines.append("In an out_of_memory row the memory columns are the peak reached before the failed allocation.")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--calls", type=int, default=30, help="timed inference calls")
    parser.add_argument("--warmup", type=int, default=5, help="untimed inference calls")
    parser.add_argument("--steps", type=int, default=10, help="timed training steps per batch size")
    parser.add_argument("--train-warmup", type=int, default=2, help="untimed training steps per batch size")
    parser.add_argument("--child", choices=VARIANTS, help=argparse.SUPPRESS)
    parser.add_argument("--child-out", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.calls, args.steps, *args.batches) < 1 or min(args.warmup, args.train_warmup) < 0:
        parser.error("calls, steps and batch sizes must be positive; warmups must not be negative")
    if args.child:
        try:
            return run_variant(args.child, args)
        except Exception:  # noqa: BLE001  report any other failure and exit 1
            traceback.print_exc()
            return 1

    wait_for_gpu()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    folder = ROOT / "runs" / f"{stamp}-two-camera-probe"
    folder.mkdir(parents=True, exist_ok=False)
    results = {"command": ["scripts/two_camera_probe.py", *sys.argv[1:]], "utc": stamp, "kernel": platform.release(),
               "gpu": "unknown GPU", "sentence": SENTENCE, "camera_shape_hwc": [HEIGHT, WIDTH, 3],
               "excluded": "data loading, video decode, augmentation, checkpoint saving, simulator", "variants": []}
    failed = False
    for variant in args.variants:
        wait_for_gpu()
        out = folder / f"{variant}.json"
        command = [sys.executable, str(Path(__file__).resolve()), "--child", variant, "--child-out", str(out),
                   "--batches", *map(str, args.batches), "--calls", str(args.calls), "--warmup", str(args.warmup),
                   "--steps", str(args.steps), "--train-warmup", str(args.train_warmup)]
        code = subprocess.run(command, check=False).returncode
        row = json.loads(out.read_text()) if out.is_file() else {"variant": variant}
        if code != 0:
            row["failure"] = f"child process exited {code}"
            failed = True
        results["variants"].append(row)
        results["gpu"] = row.get("gpu", results["gpu"])
    (folder / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    text = table(results)
    (folder / "table.txt").write_text(text)
    print(text)
    print(f"{'FAIL' if failed else 'DONE'}: {folder}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
