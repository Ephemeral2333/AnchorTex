"""训练 UV 纹理恢复模型，在 PointDreamer 初始纹理上学习残差。

输入由初始纹理、点颜色投影和掩码组成；监督目标由 data/prepare_uv.py 生成。
训练使用局部纹理块，选模型时使用完整验证纹理。best.pt 用于推理，latest.pt 用于续训。
"""

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
RUNTIME = Path("/media/data2/liyh/AnchorTex/runtime")
sys.path.insert(0, str(ROOT))
from utils.files import save_json
from data.splits import training_expansion_names, validate_uv_training_split
from models.restormer import UVResidualRestormer
from losses import masked_l1, masked_perceptual, edge_l1
from models.restormer import UPSTREAM


@torch.no_grad()
def evaluate(model, pairs, perceptual):
    """在完整验证纹理上计算有效区域的颜色误差和感知误差。"""
    # model=None 时直接评估输入纹理，作为后续选择最优模型的比较基准。
    if model is not None:
        model.eval()
    rows = []
    for name, pair in pairs.items():
        inputs = pair["input"][None].cuda()
        target, valid = pair["target"][None].cuda(), pair["valid"][None].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = inputs[:, :3] if model is None else model(inputs).float().clamp(0, 1)
            lp = masked_perceptual(perceptual, prediction, target, valid)
        rows.append(
            {
                "object": name,
                "masked_mae": float(masked_l1(prediction, target, valid) * 255),
                "masked_lpips": float(lp),
            }
        )
    return {
        "mean": {
            k: float(np.mean([row[k] for row in rows])) for k in ("masked_mae", "masked_lpips")
        },
        "per_object": rows,
    }


def save_checkpoint(path, state):
    """先写临时文件，再替换目标文件，避免中断时损坏已有权重。"""
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="UV 训练数据目录，包含 protocol.json 和各对象的 pair.pt",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="训练输出目录；已有 latest.pt 时按原配置续训"
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=1000,
        help="目标总训练步数；续训时不是额外增加的步数，默认 1000",
    )
    parser.add_argument(
        "--seed", type=int, default=417, help="随机种子，默认 417；续训时恢复检查点中的随机状态"
    )
    parser.add_argument(
        "--rendered-pairs",
        type=Path,
        help="可选的训练视图缓存；将 UV 感知损失替换为渲染视图感知损失，仅适用于原 45 对象分支",
    )
    args = parser.parse_args()
    if args.steps < 1:
        raise ValueError("Need positive training budget")
    if not 0 <= args.seed < 2**32:
        raise ValueError("Seed must fit an unsigned 32-bit integer")
    # 校验数据划分与准备状态，防止训练对象混入开发验证集或独立测试集。
    split = json.loads((args.data / "protocol.json").read_text())
    frozen = json.loads((RUNTIME / "datasets/gso_independent_v1/split.json").read_text())
    original = json.loads((RUNTIME / "datasets/derived/training_pairs_256/split.json").read_text())
    extra = []
    if "extra_training" in split:
        expansion = Path(split["extra_training"]["data"])
        extra = training_expansion_names(expansion)
        assert (
            hashlib.sha256((expansion / "protocol.json").read_bytes()).hexdigest()
            == split["extra_training"]["data_protocol_sha256"]
        )
    validate_uv_training_split(split, original, frozen, extra)
    assert json.loads((args.data / "complete.json").read_text())["objects"] == len(
        split["train"]
    ) + len(split["validation"])
    assert not set(split["train"]) & (
        set(split["validation"])
        | set(split["probe"])
        | set(frozen["validation"])
        | set(frozen["test"])
    )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    # 保存训练配置；续训时只允许延长总步数，其余设置和输入数据必须一致。
    protocol = {
        "method": "identity-initialized residual Restormer on original PointDreamer UV texture",
        "train": split["train"],
        "validation": split["validation"],
        "probe": split["probe"],
        "data": str(args.data.resolve()),
        "data_protocol_sha256": hashlib.sha256(
            (args.data / "protocol.json").read_bytes()
        ).hexdigest(),
        "seed": args.seed,
        "resolution": 1024,
        "crop": 192,
        "batch": 2,
        "lr": 2e-5,
        "steps": args.steps,
        "loss": "valid L1 + 0.2 geometrically continuous gradient L1 + 0.05 foreground spatial LPIPS-VGG",
        "selection": "sum of validation MAE and LPIPS ratios to original-PD UV control; identity checkpoint eligible",
        "initialization": json.loads((UPSTREAM / "provenance.json").read_text()),
        "output_head": "zero initialized",
        "scope": f'{len(split["train"])} training / six checkpoint-selection development objects; no independent targets in training',
    }
    if args.rendered_pairs is not None:
        rendered_protocol = json.loads((args.rendered_pairs / "protocol.json").read_text())
        assert rendered_protocol["objects"] == split["train"]
        assert rendered_protocol["pair_protocol_sha256"] == protocol["data_protocol_sha256"]
        assert (
            rendered_protocol["code_sha256"]
            == hashlib.sha256((ROOT / "data/rendering.py").read_bytes()).hexdigest()
        )
        assert json.loads((args.rendered_pairs / "complete.json").read_text())["objects"] == 45
        protocol.update(
            {
                "method": "native-UV residual Restormer with rendered-patch perceptual supervision",
                "rendered_pairs": str(args.rendered_pairs.resolve()),
                "rendered_protocol_sha256": hashlib.sha256(
                    (args.rendered_pairs / "protocol.json").read_bytes()
                ).hexdigest(),
                "loss": "valid UV L1 + 0.2 continuous UV gradient L1 + 0.05 rendered-patch spatial LPIPS-VGG",
                "sampling": "uniform training object, uniform valid rendered pixel across 20 views; native 192 UV and view patches",
            }
        )
    manifest = args.out / "protocol.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if {**previous, "steps": args.steps} != protocol or args.steps < previous["steps"]:
            raise ValueError("Protocol mismatch")
        if args.steps > previous["steps"]:
            history = args.out / "budget_extensions.json"
            changes = json.loads(history.read_text()) if history.exists() else []
            changes.append(
                {
                    "from": previous["steps"],
                    "to": args.steps,
                    "reason": "Continue unchanged native-UV training",
                }
            )
            save_json(history, changes)
            (args.out / "complete.json").unlink(missing_ok=True)
    save_json(manifest, protocol)
    # 训练对先留在 CPU 内存中；每一步只把采样的小块送入 GPU。
    # input 的 8 个通道：初始 RGB、点投影 RGB、已知颜色掩码、前景掩码。
    pairs, hashes = {}, {}
    for name in split["train"] + split["validation"]:
        path = args.data / name / "pair.pt"
        pairs[name] = torch.load(path, map_location="cpu", weights_only=True)
        assert pairs[name]["input"].shape == (8, 1024, 1024) and pairs[name]["target"].shape == (
            3,
            1024,
            1024,
        )
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    hash_path = args.out / "input_hashes.json"
    rendered, rendered_centers = {}, {}
    # 可选渲染监督额外读取视图对应关系，默认训练流程不进入此分支。
    if args.rendered_pairs is not None:
        from data.rendering import training_crop, sample_texture

        for name in split["train"]:
            path = args.rendered_pairs / f"{name}.pt"
            assert hashes[name] == rendered_protocol["sources"][name]["pair"]
            rendered[name] = torch.load(path, map_location="cpu", weights_only=True)
            assert rendered[name]["grid"].shape == (20, 512, 512, 2)
            assert rendered[name]["target"].shape == (20, 3, 512, 512)
            assert rendered[name]["valid"].shape == (20, 1, 512, 512)
            assert (
                torch.isfinite(rendered[name]["grid"]).all()
                and torch.isfinite(rendered[name]["target"]).all()
            )
            rendered_centers[name] = np.flatnonzero(rendered[name]["valid"].numpy())
            assert len(rendered_centers[name]) > 0
            hashes["rendered/" + name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if hash_path.exists() and json.loads(hash_path.read_text()) != hashes:
        raise ValueError("Training data changed")
    save_json(hash_path, hashes)
    validation = {name: pairs[name] for name in split["validation"]}
    centers = {name: np.flatnonzero(pairs[name]["valid"].numpy()) for name in split["train"]}
    model = UVResidualRestormer().cuda()
    import lpips

    perceptual = lpips.LPIPS(net="vgg", verbose=False).cuda().eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=2e-5, weight_decay=1e-4
    )
    # 两项验证误差分别除以原输入误差再相加：原输入得分为 2，越小越好。
    control_path = args.out / "input_control.json"
    if control_path.exists():
        control = json.loads(control_path.read_text())
    else:
        control = evaluate(None, validation, perceptual)
        save_json(control_path, control)
    start, best = 0, 2.0
    latest = args.out / "latest.pt"
    # 续训同时恢复模型、优化器和随机状态，让后续采样接着上次继续。
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start, best = state["step"], state["best"]
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
    elif not (args.out / "best.pt").exists():
        save_checkpoint(
            args.out / "best.pt",
            {"model": model.state_dict(), "step": 0, "validation": control["mean"]},
        )
    began = time.monotonic()
    print("START", start, "target", args.steps, "INPUT", json.dumps(control["mean"]), flush=True)
    # 每步采样两个 192×192 纹理块；验证时仍评估完整 1024×1024 纹理。
    for step in range(start + 1, args.steps + 1):
        model.train()
        batch = {key: [] for key in ("input", "target", "valid", "horizontal", "vertical")}
        if rendered:
            batch.update({key: [] for key in ("view_grid", "view_target", "view_valid")})
        for _ in range(2):
            name = random.choice(split["train"])
            pair = pairs[name]
            if rendered:
                sample = training_crop(pair, rendered[name], rendered_centers[name], random)
                for key in batch:
                    batch[key].append(sample[key])
                continue
            # 从有效监督像素附近取块；梯度掩码对应相邻像素，因此一边少一个像素。
            row, col = divmod(int(random.choice(centers[name])), 1024)
            y, x = [max(0, min(832, value - random.randrange(192))) for value in (row, col)]
            for key in batch:
                height, width = (191 if key == "vertical" else 192), (
                    191 if key == "horizontal" else 192
                )
                batch[key].append(pair[key][:, y : y + height, x : x + width])
        batch = {key: torch.stack(value).cuda() for key, value in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = model(batch["input"]).float()
            valid, target = batch["valid"], batch["target"]
            l1 = masked_l1(prediction, target, valid)
            # 仅约束三维表面连续、且两端都有有效监督的相邻像素，避免跨 UV 接缝平滑。
            horizontal = batch["horizontal"] & valid[..., :, 1:] & valid[..., :, :-1]
            vertical = batch["vertical"] & valid[..., 1:, :] & valid[..., :-1, :]
            edge = edge_l1(prediction, target, horizontal, vertical)
            if rendered:
                view_prediction = sample_texture(prediction, batch["view_grid"])
                lp = masked_perceptual(
                    perceptual, view_prediction, batch["view_target"], batch["view_valid"]
                )
            else:
                lp = masked_perceptual(perceptual, prediction, target, valid)
            # 颜色重建为主，梯度损失保留局部细节，感知损失补充视觉结构约束。
            loss = l1 + 0.2 * edge + 0.05 * lp
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite UV training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % 25 == 0:
            print("TRAIN", step, float(loss), float(l1 * 255), time.monotonic() - began, flush=True)
        # 每 250 步及最后一步验证：best.pt 保留最优权重，latest.pt 保留完整续训状态。
        if step % 250 == 0 or step == args.steps:
            result = evaluate(model, validation, perceptual)
            result["step"] = step
            save_json(args.out / f"validation_{step:05d}.json", result)
            score = sum(result["mean"][key] / control["mean"][key] for key in control["mean"])
            if score < best:
                best = score
                save_checkpoint(
                    args.out / "best.pt",
                    {"model": model.state_dict(), "step": step, "validation": result["mean"]},
                )
            save_checkpoint(
                latest,
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "best": best,
                    "python_rng": random.getstate(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(),
                },
            )
            print("VALIDATION", step, json.dumps(result["mean"]), "score", score, flush=True)
    # 完成记录指向验证集选出的最佳步数，不一定是最后一步。
    state = torch.load(args.out / "best.pt", map_location="cpu", weights_only=True)
    save_json(
        args.out / "complete.json",
        {
            "steps": args.steps,
            "selected_step": state["step"],
            "selected_validation": state["validation"],
            "seconds_in_this_process": time.monotonic() - began,
        },
    )
    print("COMPLETE", state["step"], state["validation"], flush=True)


if __name__ == "__main__":
    main()
