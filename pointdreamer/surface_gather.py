"""Surface-aware pull/gather texture fusion (Point-Anchored Surface Texturing).

For each atlas texel, project its 3D world position (`gb_pos`) into every view,
depth-test for visibility, bilinear-sample the inpainted view, and fuse with
surface-aware weights. Optional extensions:

  T0  edge weight / auto source confidence / multi-level NBF / soft depth
  T1  per-texel point-cloud anchor (PA-Gather)
  T2  footprint-aware view weights (UV/world Jacobian proxy)
  T6  recoverability diagnostics (density + footprint)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from pointdreamer.ours_utils import get_point_validation_by_depth


def _edge_weight_chw(images: torch.Tensor, strength: float) -> torch.Tensor:
    """Per-view edge boost maps, images [V,3,H,W] unflipped → [V,1,H,W]."""
    if strength <= 0:
        return torch.ones(
            (images.shape[0], 1, images.shape[2], images.shape[3]),
            device=images.device,
        )
    gray = images.mean(dim=1, keepdim=True)
    gx = F.pad((gray[:, :, :, 1:] - gray[:, :, :, :-1]).abs(), (0, 1, 0, 0))
    gy = F.pad((gray[:, :, 1:, :] - gray[:, :, :-1, :]).abs(), (0, 0, 0, 1))
    grad = gx + gy
    scale = torch.quantile(grad.flatten(), 0.90).clamp_min(1e-4)
    detail = (grad / scale).clamp(0.0, 2.0) / 2.0
    return 1.0 + float(strength) * detail


def _query_pc_anchor(
    points: torch.Tensor,
    input_xyz: torch.Tensor,
    input_rgb: torch.Tensor,
    k: int = 8,
    ball_radius: float = 0.02,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Nearest-neighbor PC stats for each texel world position.

    Returns:
        anchor_color [N,3], nn_dist [N], local_density [N], local_color_std [N]
    """
    from scipy.spatial import cKDTree
    import numpy as np

    device = points.device
    pts_np = points.detach().float().cpu().numpy()
    xyz_np = input_xyz.detach().float().cpu().numpy()
    rgb_np = input_rgb.detach().float().cpu().numpy()
    tree = cKDTree(xyz_np)
    k_eff = min(int(k), len(xyz_np))
    dists, idxs = tree.query(pts_np, k=k_eff, workers=-1)
    if k_eff == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    nn_dist = torch.from_numpy(dists[:, 0].astype(np.float32)).to(device)
    neigh_rgb = torch.from_numpy(rgb_np[idxs].astype(np.float32)).to(device)  # [N,K,3]
    neigh_d = torch.from_numpy(dists.astype(np.float32)).to(device)  # [N,K]

    # Distance-weighted mean color (inverse distance, clamp).
    w = 1.0 / neigh_d.clamp_min(1e-6)
    w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-8)
    anchor_color = (neigh_rgb * w.unsqueeze(-1)).sum(dim=1).clamp(0, 1)

    # Ball density: count of neighbors within ball_radius / k.
    in_ball = (neigh_d <= float(ball_radius)).float().sum(dim=1)
    local_density = in_ball / float(k_eff)

    # Local color std among in-ball neighbors (fallback to all k).
    mean = neigh_rgb.mean(dim=1, keepdim=True)
    var = ((neigh_rgb - mean) ** 2).mean(dim=(1, 2))
    local_color_std = var.sqrt()
    return anchor_color, nn_dist, local_density, local_color_std


def _face_uv_world_stretch(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    uvs: torch.Tensor,
    mesh_tex_idx: torch.Tensor,
) -> torch.Tensor:
    """Per-face world-area / UV-area stretch (world units per UV unit)."""
    device = vertices.device
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    world_area = 0.5 * torch.linalg.cross(v1 - v0, v2 - v0).norm(dim=-1).clamp_min(1e-12)

    uv_idx = mesh_tex_idx.long().clamp_min(0)
    # Guard against padded -1 indices (same trick as screen_splat).
    n_uv = uvs.shape[0]
    uv_idx = uv_idx.clamp(0, n_uv - 1)
    t0 = uvs[uv_idx[:, 0]]
    t1 = uvs[uv_idx[:, 1]]
    t2 = uvs[uv_idx[:, 2]]
    e1 = t1 - t0
    e2 = t2 - t0
    uv_area = 0.5 * (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).abs().clamp_min(1e-12)
    stretch = (world_area / uv_area).to(device)
    return stretch


def _apply_nbf_multilevel(
    visibility: torch.Tensor,
    per_pixel_mask: torch.Tensor,
    tex_res: int,
    view_num: int,
    point_uvs: torch.Tensor,
    point_depths: torch.Tensor,
    mesh_normalized_depths: torch.Tensor,
    cam_res: int,
    depth_offset: float,
    kernels: list[int],
    save_img_path: str | None,
) -> torch.Tensor:
    """Progressive NBF: start from strongest shrink, fall back toward raw visibility."""
    from pointdreamer.unproject import get_shrinked_per_view_per_pixel_visibility_torch

    device = visibility.device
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

    # Start from level 0 (strongest); for texels with zero views, OR in next levels.
    vis = shrinked[0].permute(1, 2, 0)[per_pixel_mask].permute(1, 0)  # [V,N]
    for k in range(1, shrinked.shape[0]):
        left = vis.sum(0)
        if (left >= 1).all():
            break
        need = left < 1
        next_vis = shrinked[k].permute(1, 2, 0)[per_pixel_mask].permute(1, 0)
        vis[:, need] = vis[:, need] | next_vis[:, need]

    left = vis.sum(0)
    if (left < 1).any():
        raw, _ = get_point_validation_by_depth(
            cam_res, point_uvs, point_depths, mesh_normalized_depths,
            offset=depth_offset, vis=False,
        )
        vis[:, left < 1] = vis[:, left < 1] | raw[:, left < 1]
    return vis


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
    # T0
    edge_weight_strength: float = 0.0,
    soft_depth_tau: float = 0.0,
    nbf_multilevel: bool = False,
    # T1 point-cloud anchor
    input_xyz: torch.Tensor | None = None,
    input_rgb: torch.Tensor | None = None,
    anchor_mode: str = "none",
    anchor_alpha: float = 0.0,
    anchor_density_driven: bool = False,
    anchor_k: int = 8,
    anchor_ball_radius: float = 0.02,
    anchor_d_tau: float = 0.02,
    anchor_rho_tau: float = 0.5,
    anchor_sigma_tau: float = 0.15,
    # T2 footprint
    use_footprint: bool = False,
    footprint_power: float = 1.0,
    footprint_replace_cosine: bool = False,
    uvs: torch.Tensor | None = None,
    mesh_tex_idx: torch.Tensor | None = None,
    # T6
    return_diagnostics: bool = False,
) -> tuple:
    """Pull colors from multi-view images into the xatlas texture.

    Returns:
        atlas [R,R,3], painted [R,R] bool; optionally a diagnostics dict.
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
    atlas_yx = torch.stack([yy, xx], dim=-1)[per_pixel_mask].long()  # [N,2]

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

    # Soft depth residual weight (T0): closer-to-surface samples preferred.
    soft_depth_w = None
    if soft_depth_tau and soft_depth_tau > 0:
        point_pixels = (point_uvs * cam_res).clamp(0, cam_res - 1)
        # match get_point_validation_by_depth pixel indexing (y, x)
        py = point_pixels[..., 1].long()
        px = point_pixels[..., 0].long()
        ref = mesh_normalized_depths[
            torch.arange(view_num, device=device).view(-1, 1),
            py,
            px,
        ]
        residual = (point_depths - ref).abs()
        soft_depth_w = torch.exp(-residual / float(soft_depth_tau))  # [V,N]

    # Optional NBF shrink on atlas visibility maps.
    if use_nbf:
        kernels = edge_dilate_kernels if edge_dilate_kernels is not None else [5]
        if nbf_multilevel:
            visibility = _apply_nbf_multilevel(
                visibility, per_pixel_mask, tex_res, view_num,
                point_uvs, point_depths, mesh_normalized_depths,
                cam_res, depth_offset, kernels, save_img_path,
            )
        else:
            from pointdreamer.unproject import get_shrinked_per_view_per_pixel_visibility_torch

            levels = max(tex_res // 256, 1)
            kernel_sizes = list(kernels) * levels
            per_atlas_vis = torch.zeros((tex_res, tex_res, view_num), device=device, dtype=torch.bool)
            per_atlas_vis[per_pixel_mask] = visibility.permute(1, 0)
            shrinked = get_shrinked_per_view_per_pixel_visibility_torch(
                per_pixel_mask,
                per_atlas_vis,
                kernel_sizes=kernel_sizes,
                save_path=None if save_img_path is None else f"{save_img_path}/gather_nbf",
            )
            visibility = shrinked[0].permute(1, 2, 0)[per_pixel_mask].permute(1, 0)
            left = visibility.sum(0)
            if (left < 1).any():
                visibility[:, left < 1] = visibility[:, left < 1] | (
                    get_point_validation_by_depth(
                        cam_res, point_uvs, point_depths, mesh_normalized_depths,
                        offset=depth_offset, vis=False,
                    )[0][:, left < 1]
                )

    # Optional edge weights (T0).
    edge_maps = None
    if edge_weight_strength and edge_weight_strength > 0:
        edge_maps = _edge_weight_chw(images, edge_weight_strength)  # [V,1,H,W]

    # Normals / dirs needed for both sampling mip and view weights.
    normals = F.normalize(f_normals.float().to(device), dim=1)
    dirs = F.normalize(base_dirs.float().to(device), dim=1)
    face_n = normals[face_ids.clamp_min(0)]  # [N,3]

    # Precompute face stretch if footprint sampling needs mip level later.
    face_stretch = None
    if use_footprint and uvs is not None and mesh_tex_idx is not None:
        stretch_all = _face_uv_world_stretch(vertices, faces, uvs.to(device), mesh_tex_idx.to(device))
        face_stretch = stretch_all[face_ids.clamp_min(0)]  # [N]

    # Bilinear / footprint-mip pull from each view (flip to match nvdiffrast / unproject).
    sampled = []
    conf_sampled = []
    edge_sampled = []
    for i in range(view_num):
        view_img = torch.flip(images[i], [1])  # CHW
        uv = point_uvs[i].float().clamp(0, 1)
        grid = (uv * 2.0 - 1.0).view(1, -1, 1, 2)
        if use_footprint and face_stretch is not None:
            # Approximate screen footprint in pixels → choose mip level.
            # Larger footprint → sample coarser mip (anti-alias grazing stretch).
            depth_i = point_depths[i].clamp_min(1e-3)
            cos_i = (face_n @ dirs[i]).clamp_min(min_view_weight)
            fp_px = (face_stretch / float(tex_res) * cos_i / depth_i * float(view_img_res)).clamp_min(1e-4)
            # Build a simple 2-level pyramid and lerp (cheap EWA proxy).
            img0 = view_img.unsqueeze(0)
            img1 = F.avg_pool2d(img0, kernel_size=2, stride=2)
            img1_up = F.interpolate(img1, size=(view_img_res, view_img_res), mode="bilinear", align_corners=False)
            # Undersampled texels (fp < 1px, typically grazing) need coarser mip.
            mip_n = ((1.0 / fp_px).log2().clamp(0, 1)).view(1, 1, -1, 1)
            c0 = F.grid_sample(img0, grid, mode="bilinear", padding_mode="border", align_corners=False)
            c1 = F.grid_sample(img1_up, grid, mode="bilinear", padding_mode="border", align_corners=False)
            color = ((1.0 - mip_n) * c0 + mip_n * c1)[0, :, :, 0].t()
        else:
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

        if edge_maps is not None:
            em = torch.flip(edge_maps[i], [1])
            ev = F.grid_sample(
                em.unsqueeze(0),
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )[0, 0, :, 0]
            edge_sampled.append(ev.clamp_min(1e-4))

    sampled_colors = torch.stack(sampled, dim=1)  # [N,V,3]

    cos_sim = (face_n @ dirs.t()).clamp_min(min_view_weight)  # [N,V]
    candidate = visibility.permute(1, 0).bool()  # [N,V]

    # Footprint-aware weights (T2).
    footprint = None
    if use_footprint and face_stretch is not None:
        # Approximate projected texel size in source pixels.
        # larger = better (more source pixels inform this texel).
        depth_n = point_depths.permute(1, 0).clamp_min(1e-3)  # [N,V]
        footprint = (
            face_stretch.unsqueeze(1)
            / float(tex_res)
            * cos_sim
            / depth_n
            * float(view_img_res)
        ).clamp_min(1e-4)
        if footprint_replace_cosine:
            weights = footprint.pow(float(footprint_power)) * candidate.float()
        else:
            weights = (
                cos_sim.pow(view_weight_power)
                * footprint.pow(float(footprint_power))
                * candidate.float()
            )
    else:
        weights = cos_sim.pow(view_weight_power) * candidate.float()

    if soft_depth_w is not None:
        weights = weights * soft_depth_w.permute(1, 0)

    if conf_sampled:
        conf_mat = torch.stack(conf_sampled, dim=1)  # [N,V]
        weights = weights * conf_mat.pow(float(confidence_power))

    if edge_sampled:
        edge_mat = torch.stack(edge_sampled, dim=1)
        weights = weights * edge_mat

    # Soft mean for conflict suppression (optionally against PC anchor).
    w_sum = weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
    soft = weights / w_sum

    # Point-cloud anchor (T1).
    anchor_color = None
    nn_dist = None
    local_density = None
    local_color_std = None
    alpha = None
    if (
        anchor_mode in {"blend", "conflict_anchor"}
        and input_xyz is not None
        and input_rgb is not None
    ):
        anchor_color, nn_dist, local_density, local_color_std = _query_pc_anchor(
            points, input_xyz, input_rgb,
            k=int(anchor_k), ball_radius=float(anchor_ball_radius),
        )
        if anchor_density_driven:
            # High density, small nn dist, low color variance → trust PC more.
            a_d = torch.exp(-nn_dist / max(float(anchor_d_tau), 1e-6))
            a_rho = local_density.clamp(0, 1)  # already normalized by k
            a_sig = torch.exp(-local_color_std / max(float(anchor_sigma_tau), 1e-6))
            alpha = (a_d * a_rho * a_sig).clamp(0, 1)
            # Optional ceiling: anchor_alpha in (0,1] scales the density-driven gate.
            if 0.0 < float(anchor_alpha) <= 1.0:
                alpha = alpha * float(anchor_alpha)
            alpha = alpha.clamp(0, 1)
        else:
            alpha = torch.full((point_num,), float(anchor_alpha), device=device)

    if conflict_tau > 0:
        if anchor_mode == "conflict_anchor" and anchor_color is not None:
            mean_color = anchor_color
        else:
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

    if anchor_mode == "blend" and anchor_color is not None and alpha is not None:
        a = alpha.unsqueeze(1)
        fused = a * anchor_color + (1.0 - a) * fused

    atlas = torch.zeros((tex_res, tex_res, 3), device=device)
    painted = torch.zeros((tex_res, tex_res), device=device, dtype=torch.bool)
    atlas[atlas_yx[valid_points, 0], atlas_yx[valid_points, 1]] = fused[valid_points]
    painted[atlas_yx[valid_points, 0], atlas_yx[valid_points, 1]] = True

    # Fill any valid-but-unpainted atlas texels from nearest painted neighbor.
    valid = per_pixel_mask
    if (~painted & valid).any() and painted.any():
        from pointdreamer.screen_splat_surface import nearest_fill

        atlas = nearest_fill(atlas, painted, valid)

    if not return_diagnostics:
        return atlas, painted

    # T6 recoverability: frequency ceiling from density × best-view footprint.
    recoverability = torch.zeros((tex_res, tex_res), device=device)
    density_map = torch.zeros((tex_res, tex_res), device=device)
    footprint_map = torch.zeros((tex_res, tex_res), device=device)
    if local_density is not None:
        density_map[atlas_yx[:, 0], atlas_yx[:, 1]] = local_density
    if footprint is not None:
        best_fp = footprint.max(dim=1).values
        footprint_map[atlas_yx[:, 0], atlas_yx[:, 1]] = best_fp
        # Normalize footprint to [0,1] via 90th percentile.
        scale = torch.quantile(best_fp.clamp_min(0), 0.90).clamp_min(1e-6)
        fp_n = (best_fp / scale).clamp(0, 1)
        dens = local_density if local_density is not None else torch.ones_like(fp_n)
        recoverability[atlas_yx[:, 0], atlas_yx[:, 1]] = (dens * fp_n).clamp(0, 1)
    elif local_density is not None:
        recoverability[atlas_yx[:, 0], atlas_yx[:, 1]] = local_density.clamp(0, 1)

    diag = {
        "recoverability": recoverability,
        "density_map": density_map,
        "footprint_map": footprint_map,
        "nn_dist": nn_dist,
        "alpha": alpha,
        "anchor_color": anchor_color,
    }
    return atlas, painted, diag
