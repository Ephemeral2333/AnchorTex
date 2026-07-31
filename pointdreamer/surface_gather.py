"""Surface-aware pull/gather texture fusion.

For each atlas texel, project its 3D world position (`gb_pos`) into every view,
depth-test for visibility, bilinear-sample the inpainted view, and fuse with
surface-aware weights (normal cosine power, optional conflict / confidence,
sharpen_power toward winner-take-all).

This replaces push/scatter screen-splat for high-frequency detail (clock dials
etc.) without changing mesh geometry.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from pointdreamer.ours_utils import get_point_validation_by_depth


def surface_gather_fuse(
    images: torch.Tensor,
    vertices: torch.Tensor,
    faces: torch.Tensor,
    f_normals: torch.Tensor,
    xatlas: dict,
    cams,
    base_dirs: torch.Tensor,
    cam_res: int,
    mesh_normalized_depths: torch.Tensor,
    view_weight_power: float = 3.0,
    min_view_weight: float = 0.02,
    sharpen_power: float = 4.0,
    conflict_tau: float = 0.04,
    source_confidence: torch.Tensor | None = None,
    confidence_power: float = 1.0,
    depth_offset: float = 0.0001,
    use_nbf: bool = False,
    edge_dilate_kernels: list[int] | None = None,
    save_img_path: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pull colors from multi-view images into the xatlas texture.

    Args:
        images: [V, 3, H, W] inpainted views in image orientation (top-left origin).
        xatlas: must contain `gb_pos` [1,R,R,3], `mask` [1,R,R,1],
            `per_atlas_pixel_face_id` [1,R,R].
        mesh_normalized_depths: [V, cam_res, cam_res] from nvdiffrast.
        view_weight_power: cosine(n, view_dir) raised to this power.
        sharpen_power: extra power on fused weights (1 = soft average, >>1 ~ argmax).
        conflict_tau: if >0, down-weight views that disagree with the soft mean.
        use_nbf: optional Non-Border-First shrink (from classic unproject).

    Returns:
        atlas: [R, R, 3] float texture
        painted: [R, R] bool mask of written texels
    """
    device = images.device
    view_num = images.shape[0]
    view_h, view_w = images.shape[2], images.shape[3]
    assert view_h == view_w, "square views expected"
    view_img_res = view_h

    mask = xatlas["mask"]
    gb_pos = xatlas["gb_pos"]
    per_atlas_pixel_face_id = xatlas["per_atlas_pixel_face_id"]
    tex_res = mask.shape[1]

    per_pixel_mask = mask[0, :, :, 0].bool()  # [R,R]
    points = gb_pos[0][per_pixel_mask]  # [N,3]
    face_ids = per_atlas_pixel_face_id[0][per_pixel_mask].long()  # [N]
    point_num = points.shape[0]

    yy, xx = torch.meshgrid(
        torch.arange(tex_res, device=device),
        torch.arange(tex_res, device=device),
        indexing="ij",
    )
    atlas_yx = torch.stack([yy, xx], dim=-1)[per_pixel_mask].long()  # [N,2] (row, col)

    # Project atlas texels into each camera (NDC xy + depth).
    transformed = torch.zeros((view_num, point_num, 3), device=device)
    for i, cam in enumerate(cams):
        transformed[i] = cam.transform(points)
    point_depths = transformed[..., 2]
    point_uvs_ndc = transformed[..., :2]
    point_uvs = point_uvs_ndc * 0.5 + 0.5  # [V,N,2] in [0,1]

    # Depth visibility against rasterized mesh depth buffer.
    visibility, _ = get_point_validation_by_depth(
        cam_res,
        point_uvs,
        point_depths,
        mesh_normalized_depths,
        offset=depth_offset,
        vis=False,
    )  # [V,N]

    # Optional NBF shrink on atlas visibility maps.
    if use_nbf:
        from pointdreamer.unproject import get_shrinked_per_view_per_pixel_visibility_torch

        kernels = edge_dilate_kernels if edge_dilate_kernels is not None else [5]
        # Match classic unproject: list repetition scales #levels with atlas res,
        # keeping each kernel odd (even kernels break dilate size by 1).
        levels = max(tex_res // 256, 1)
        kernel_sizes = list(kernels) * levels
        per_atlas_vis = torch.zeros((tex_res, tex_res, view_num), device=device, dtype=torch.bool)
        per_atlas_vis[per_pixel_mask] = visibility.permute(1, 0)
        shrinked = get_shrinked_per_view_per_pixel_visibility_torch(
            per_pixel_mask,
            per_atlas_vis,
            kernel_sizes=kernel_sizes,
            save_path=None if save_img_path is None else f"{save_img_path}/gather_nbf",
        )  # [K,V,R,R]
        visibility = shrinked[0].permute(1, 2, 0)[per_pixel_mask].permute(1, 0)  # [V,N]
        # Fall back to raw visibility for texels that lost all views after shrink.
        left = visibility.sum(0)
        if (left < 1).any():
            visibility[:, left < 1] = visibility[:, left < 1] | (
                get_point_validation_by_depth(
                    cam_res, point_uvs, point_depths, mesh_normalized_depths,
                    offset=depth_offset, vis=False,
                )[0][:, left < 1]
            )

    # Bilinear pull from each view (flip to match nvdiffrast / unproject convention).
    sampled = []
    conf_sampled = []
    for i in range(view_num):
        view_img = torch.flip(images[i], [1])  # CHW
        uv = point_uvs[i].float().clamp(0, 1)
        grid = (uv * 2.0 - 1.0).view(1, -1, 1, 2)
        color = F.grid_sample(
            view_img.unsqueeze(0),
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )[0, :, :, 0].t()  # [N,3]
        sampled.append(color)

        if source_confidence is not None:
            conf = source_confidence[i]
            if conf.dim() == 3:
                conf = conf[:1]
            conf = torch.flip(conf, [1])
            conf_val = F.grid_sample(
                conf.unsqueeze(0),
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )[0, 0, :, 0]  # [N]
            conf_sampled.append(conf_val.clamp_min(1e-4))
    sampled_colors = torch.stack(sampled, dim=1)  # [N,V,3]

    # Normal / view-direction weights.
    normals = F.normalize(f_normals.float().to(device), dim=1)
    dirs = F.normalize(base_dirs.float().to(device), dim=1)
    face_n = normals[face_ids.clamp_min(0)]  # [N,3]
    # similarity [N,V]
    sim = (face_n @ dirs.t()).clamp_min(min_view_weight).pow(view_weight_power)
    candidate = visibility.permute(1, 0).bool()  # [N,V]
    weights = sim * candidate.float()

    if conf_sampled:
        conf_mat = torch.stack(conf_sampled, dim=1)  # [N,V]
        weights = weights * conf_mat.pow(float(confidence_power))

    # Soft mean for conflict suppression.
    w_sum = weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
    soft = weights / w_sum
    if conflict_tau > 0:
        mean_color = (sampled_colors * soft.unsqueeze(-1)).sum(dim=1)  # [N,3]
        diff = (sampled_colors - mean_color.unsqueeze(1)).abs().mean(dim=2)  # [N,V]
        weights = weights * torch.exp(-diff / conflict_tau)
        w_sum = weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
        soft = weights / w_sum

    # Sharpen toward winner-take-all.
    if sharpen_power != 1.0:
        weights = weights.clamp_min(1e-8).pow(float(sharpen_power))
        weights = weights * candidate.float()
        w_sum = weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
        soft = weights / w_sum

    fused = (sampled_colors * soft.unsqueeze(-1)).sum(dim=1)  # [N,3]
    valid_points = (w_sum.squeeze(1) > 1e-8) & (candidate.sum(dim=1) > 0)

    atlas = torch.zeros((tex_res, tex_res, 3), device=device)
    painted = torch.zeros((tex_res, tex_res), device=device, dtype=torch.bool)
    atlas[atlas_yx[valid_points, 0], atlas_yx[valid_points, 1]] = fused[valid_points]
    painted[atlas_yx[valid_points, 0], atlas_yx[valid_points, 1]] = True

    # Fill any valid-but-unpainted atlas texels from nearest painted neighbor
    # (should be rare with pull; keeps complete_unseen_by neighbor path happier).
    valid = per_pixel_mask
    if (~painted & valid).any() and painted.any():
        from pointdreamer.screen_splat_surface import nearest_fill

        atlas = nearest_fill(atlas, painted, valid)

    return atlas, painted
