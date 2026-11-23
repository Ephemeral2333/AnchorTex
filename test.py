"""加载训练好的模型，基于已有 PointDreamer 结果生成带纹理网格。

本入口做模型推理，不是单元测试。默认使用验证划分；--split test 指独立最终测试划分。
输出 uv_restored（模型恢复）和 uv_projected（恢复后再约束点颜色）两套纹理，几何不变。
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent
RUNTIME = Path("/media/data2/liyh/AnchorTex/runtime")
sys.path.insert(0, str(ROOT))
from utils.files import save_json
from data.splits import independent_names
from models.restormer import UVResidualRestormer
from data.uv import load_uv_input, input_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training",
        type=Path,
        required=True,
        help="已完成的训练目录，包含 best.pt、protocol.json 和 complete.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="结果目录，按 30k/对象名/输出模式/models 保存 OBJ、MTL 和 PNG",
    )
    parser.add_argument(
        "--validation-baseline",
        "--independent-baseline",
        type=Path,
        help="已完成的 PointDreamer 基线目录；不指定时使用原开发集的 output/baseline",
    )
    parser.add_argument(
        "--stage1",
        type=Path,
        help="可选的 Stage-1 原生表面结果目录（替代 output/baseline 作为开发集输入纹理来源）",
    )
    parser.add_argument(
        "--split",
        choices=("validation", "test"),
        default="validation",
        help="独立数据划分，默认 validation；test 必须显式提供对应基线目录",
    )
    args = parser.parse_args()
    if args.split == "test" and args.validation_baseline is None:
        parser.error("--split test requires --independent-baseline")
    # 只使用已完成训练选出的 best.pt；先检查训练记录与数据范围。
    training = json.loads((args.training / "protocol.json").read_text())
    complete = json.loads((args.training / "complete.json").read_text())
    assert complete["steps"] == training["steps"]
    names = training["validation"] + training["probe"]
    assert len(names) == len(set(names)) == 9 and not set(names) & set(training["train"])
    baseline = args.stage1 if args.stage1 is not None else (ROOT / "output/baseline")
    raw_inputs = {}
    # 独立划分使用已冻结的对象名单与原始点云，并核对基线输入的哈希。
    if args.validation_baseline is not None:
        baseline = args.validation_baseline
        frozen = json.loads((RUNTIME / "datasets/gso_independent_v1/split.json").read_text())
        names = independent_names(frozen, args.split)
        reference = json.loads((baseline / "protocol.json").read_text())
        assert reference["objects"] == names and json.loads(
            (baseline / "complete.json").read_text()
        )["objects"] == len(names)
        assert not set(names) & set(training["train"])
        for name in names:
            path = RUNTIME / "datasets/gso_independent_v1" / f"{args.split}_inputs" / f"{name}.ply"
            if hashlib.sha256(path.read_bytes()).hexdigest() != reference["input_sha256"][name]:
                raise ValueError("Frozen validation observations changed")
            raw_inputs[name] = path
    checkpoint = args.training / "best.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert state["step"] == complete["selected_step"]
    # 记录权重和输入来源；同一输出目录不能混用不同模型或数据。
    protocol = {
        "method": "native-1024 UV residual restoration of PointDreamer + optional final 3D projection",
        "objects": names,
        "modes": ["uv_restored", "uv_projected"],
        "resolution": 1024,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "selected_step": state["step"],
        "training_protocol_sha256": hashlib.sha256(
            (args.training / "protocol.json").read_bytes()
        ).hexdigest(),
        "sources": {
            name: input_hashes(
                baseline / "meshes" / name / "models", baseline / "meshes" / name / "input_pc.ply"
            )
            for name in names
        },
        "GT_in_inference": False,
        "scope": "nine non-training development objects; six used for checkpoint selection",
    }
    if raw_inputs:
        protocol.update(
            {
                "baseline": str(baseline.resolve()),
                "baseline_protocol_sha256": hashlib.sha256(
                    (baseline / "protocol.json").read_bytes()
                ).hexdigest(),
                "input_sha256": reference["input_sha256"],
                "scope": "16 pre-frozen new validation objects; no training or checkpoint selection on these identities; not final test",
            }
        )
        if args.split == "test":
            protocol.update(
                {
                    "split": "test",
                    "scope": "frozen 64-object final test; no training or model selection",
                }
            )
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text()) != protocol:
        raise ValueError("Protocol mismatch")
    save_json(manifest, protocol)
    import nvdiffrast.torch as dr

    context = dr.RasterizeCudaContext(device="cuda")
    torch.set_num_threads(4)
    # 直接加载训练权重，不再加载 Restormer 的初始化权重；关闭梯度以节省显存。
    model = UVResidualRestormer(pretrained=False).cuda().eval().requires_grad_(False)
    model.load_state_dict(state["model"], strict=True)
    del state
    for name in names:
        source = baseline / "meshes" / name
        dest = args.out / "30k" / name
        dest.mkdir(parents=True, exist_ok=True)
        # 已完成的对象或模式直接跳过，允许中断后继续生成。
        if all((dest / mode / "complete.json").exists() for mode in protocol["modes"]):
            continue
        # 只读取基线纹理、几何和输入点颜色；这里不读取 GT 目标纹理。
        data = load_uv_input(
            source / "models", source / "input_pc.ply", context, raw_inputs.get(name)
        )
        save_json(dest / "input_audit.json", data["audit"])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = model(data["input"][None])[0].float().clamp(0, 1)
        for mode in protocol["modes"]:
            folder = dest / mode
            if (folder / "complete.json").exists():
                continue
            texture, audit = prediction, {}
            # 第二套结果用三维输入点颜色约束纹理；投影算子使用 [-1, 1] 颜色范围。
            if mode == "uv_projected":
                texture, audit = data["operator"].project(
                    prediction * 2 - 1, data["colors"] * 2 - 1, data["confidence"]
                )
                texture = (texture * 0.5 + 0.5).clamp(0, 1)
            # 张量按 UV 底部起始存储，PNG 按顶部起始存储，导出时翻转纵向。
            array = (texture.permute(1, 2, 0).flip(0).cpu().numpy() * 255).round().astype(np.uint8)
            (folder / "models").mkdir(parents=True, exist_ok=True)
            # 只替换纹理；复制原 OBJ/MTL，保持拓扑和 UV 对应关系。
            for suffix in (".obj", ".mtl"):
                shutil.copy2(source / "models" / f"model_normalized{suffix}", folder / "models")
            Image.fromarray(array).save(folder / "models/model_normalized.png")
            # 用实际保存的 8 位纹理计算观测误差，把量化误差也计入记录。
            saved = torch.tensor(array[::-1].copy(), device="cuda").float().permute(2, 0, 1) / 255
            audit["saved_observed_mae_255"] = float(
                (data["operator"].sample(saved) - data["colors"]).abs().mean() * 255
            )
            save_json(folder / "projection.json", audit)
            save_json(
                folder / "complete.json",
                {
                    "object": name,
                    "mode": mode,
                    "geometry_unchanged": True,
                    "GT_in_inference": False,
                },
            )
            print("COMPLETE", name, mode, audit["saved_observed_mae_255"], flush=True)


if __name__ == "__main__":
    main()
