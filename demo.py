
print('start import')
import datetime
import sys

from tqdm import tqdm

from baselines.spr import recon_one_shape_SPR
sys.path.append('models/POCO')
import shutil
import numpy as np
import torch
device = torch.device('cuda')
import kaolin as kal
import nvdiffrast
# try:
#     glctx = nvdiffrast.torch.RasterizeGLContext(False, device=device) #
# except:
#     glctx = nvdiffrast.torch.RasterizeCudaContext(device=device)
glctx = nvdiffrast.torch.RasterizeCudaContext(device=device)
from utils.logger_util import get_logger
from munch import Munch
import yaml
from pointdreamer.ours_utils import *
from pointdreamer.unproject import unproject,dilate_atlas,paint_invisible_areas_by_optimize,paint_invisible_areas_by_neighbors
from utils.other_utils import read_ply_xyzrgb,save_colored_pc_ply
from utils.camera_utils import create_cameras, create_cameras_from_eyes, get_cam_Ks_RTs_from_locations
from utils.utils_2d import save_CHW_RGBA_img, save_CHW_RGB_img, dilate_foreground
from models.POCO.generate_1 import POCO_get_geo,create_POCO_network,POCO_config
import time

import argparse
import kiui
import PIL.Image
print('finish import')
kiui.seed_everything(42)


def sd_refine_inpainted_views(inpainted_images, hard_mask0s, sd_cfg, save_img_path,
                               depth_maps=None):
    """Apply Stable Diffusion / FLUX.1 Fill (optionally ControlNet depth) inpainting
    on each DDNM-inpainted view.

    Args:
        inpainted_images: [V, 3, H, W] float tensor in [0, 1]
        hard_mask0s:      [V, 3, H, W] foreground mask
        sd_cfg:           Munch / dict – keys: model_id, strength, size, steps,
                          guidance_scale, prompt, negative_prompt.
                          Optional extra keys:
                            use_flux_fill (bool) – use FLUX.1 Fill instead of SD
                            use_controlnet_depth (bool)
                            depth_model_id (str)
                            control_scale (float)
        save_img_path:    directory where {i}_sd_refined.png will be saved
        depth_maps:       optional [V, H, W] float tensor in [0, 1] – per-view
                          normalized depth maps for ControlNet guidance

    Returns:
        refined: [V, 3, H, W] float tensor in [0, 1]
    """
    import numpy as np
    from PIL import Image

    model_id        = sd_cfg.get('model_id', 'runwayml/stable-diffusion-inpainting')
    strength        = float(sd_cfg.get('strength', 0.15))
    size            = int(sd_cfg.get('size', 512))
    steps           = int(sd_cfg.get('steps', 35))
    guidance_scale  = float(sd_cfg.get('guidance_scale', 7.5))
    prompt          = sd_cfg.get('prompt', '')
    neg_prompt      = sd_cfg.get('negative_prompt', 'blurry, distorted, cartoon')
    use_cn_depth    = bool(sd_cfg.get('use_controlnet_depth', False))
    depth_model_id  = sd_cfg.get('depth_model_id', 'lllyasviel/control_v11f1p_sd15_depth')
    ctrl_scale      = float(sd_cfg.get('control_scale', 0.7))

    V, _, H, W = inpainted_images.shape
    refined = inpainted_images.clone()

    dtype = torch.float16

    if use_cn_depth and depth_maps is not None:
        from diffusers import ControlNetModel, StableDiffusionControlNetInpaintPipeline
        print(f'[SD+ControlNet depth refine] loading {depth_model_id} …')
        controlnet = ControlNetModel.from_pretrained(depth_model_id, torch_dtype=dtype)
        pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
            model_id, controlnet=controlnet, torch_dtype=dtype,
            safety_checker=None, requires_safety_checker=False,
        ).to('cuda')
    else:
        from diffusers import AutoPipelineForInpainting
        print(f'[SD refine] loading {model_id} …')
        pipe = AutoPipelineForInpainting.from_pretrained(
            model_id, torch_dtype=dtype, use_safetensors=False,
        ).to('cuda')
        use_cn_depth = False

    if hasattr(pipe, 'enable_attention_slicing'):
        pipe.enable_attention_slicing()

    for i in range(V):
        img_np  = inpainted_images[i].permute(1, 2, 0).cpu().float().numpy()
        mask_np = hard_mask0s[i, 0].cpu().float().numpy()

        init_pil = Image.fromarray(
            (img_np * 255).clip(0, 255).astype(np.uint8)
        ).resize((size, size), Image.BICUBIC)
        mask_pil = Image.fromarray(
            (mask_np * 255).clip(0, 255).astype(np.uint8), mode='L'
        ).resize((size, size), Image.NEAREST)

        gen = torch.Generator(device='cuda').manual_seed(1234 + i)

        if use_cn_depth:
            d_np = depth_maps[i].cpu().float().numpy()
            depth_rgb = np.stack([d_np, d_np, d_np], axis=-1)
            depth_pil = Image.fromarray(
                (depth_rgb * 255).clip(0, 255).astype(np.uint8)
            ).resize((size, size), Image.BICUBIC)
            out = pipe(
                prompt=prompt, negative_prompt=neg_prompt,
                image=init_pil, mask_image=mask_pil,
                control_image=depth_pil,
                strength=strength,
                num_inference_steps=steps, guidance_scale=guidance_scale,
                controlnet_conditioning_scale=ctrl_scale,
                generator=gen,
            ).images[0]
        else:
            out = pipe(
                prompt=prompt, negative_prompt=neg_prompt,
                image=init_pil, mask_image=mask_pil,
                num_inference_steps=steps, guidance_scale=guidance_scale,
                strength=strength, generator=gen,
            ).images[0]

        out_small = out.resize((W, H), Image.BICUBIC)
        out_t = torch.from_numpy(
            np.array(out_small).astype(np.float32) / 255.0
        ).permute(2, 0, 1).to(inpainted_images.device)
        refined[i] = out_t

        if save_img_path is not None:
            out_small.save(os.path.join(save_img_path, f'{i}_sd_refined.png'))

        mode_str = 'CN+depth' if use_cn_depth else 'SD'
        print(f'[{mode_str} refine] view {i}/{V-1} done')

    del pipe
    torch.cuda.empty_cache()
    return refined



def colorize_one_mesh(
        # name,root_path,cls_id,
        #             load_exist_dense_img_path,
                    coords,colors, # input point cloud
                    vertices,faces,f_normals, # untextured mesh

                    xatlas_dict,
                    camera_info,
                    view_num,res,cam_res,refine_res,
                     #
                    device,
                    save_img_path,

                    point_validation_by_o3d,refine_point_validation_by_remove_abnormal_depth,hidden_point_removal_radius,


                    texture_gen_method,point_size,edge_point_size,

                    crop_img, crop_padding,mask_ratio_thresh,
                    optimize_from,
                    edge_dilate_kernels,
                    complete_unseen_by,
                  

                    inpainter,glctx,
                    logger,

                    xatlas_texture_res,


                    **kwargs):
    
    base_dirs = camera_info['base_dirs']
    cams = camera_info['cams']
    cam_RTs = camera_info['cam_RTs']
    cam_K = camera_info['cam_K']
    eye_positions = camera_info['eye_positions']
    up_dirs = camera_info['up_dirs']

    uvs = xatlas_dict['uvs']
    mesh_tex_idx = xatlas_dict['mesh_tex_idx']
    gb_pos = xatlas_dict['gb_pos']
    mask = xatlas_dict['mask']
    per_atlas_pixel_face_id = xatlas_dict['per_atlas_pixel_face_id']

    with torch.no_grad():
       

        projected_points = coords
   


        ''' Prepare data for projecting (rendering) 3D to 2D'''

        start_project = time.time()
        hard_masks, face_idxs, mesh_normalized_depths, vertice_uvs, uv_centers, uv_scales,padding,point_uvs,point_depths = \
            get_rendered_hard_mask_and_face_idx_batch(cams, vertices, faces, projected_points,glctx=glctx,
                                                      rescale=crop_img,padding=crop_padding)




        '''get muti-view images'''
       
        # Hidden Point Removal
        if cam_res != res:
            hard_masks = transforms.Resize((res,res))(hard_masks.unsqueeze(1).float()).squeeze(1).bool() # N,cam_res,cam_res


        point_validation1,_ = get_point_validation_by_depth(cam_res,point_uvs,point_depths,mesh_normalized_depths,offset = 0.0001)
        if point_validation_by_o3d:
            point_validation2 = get_point_validation_by_o3d(projected_points,eye_positions,hidden_point_removal_radius)
            point_validation = torch.logical_or(point_validation1,point_validation2)
        else:
            point_validation = point_validation1
        

        if refine_point_validation_by_remove_abnormal_depth: # False by default
            point_validation = refine_point_validation(cam_RTs,cam_K, refine_res,
                            hard_masks, point_validation, point_uvs, projected_points,save_img_path)


        # get sparse img
        point_pixels = point_uvs * res   # [num_cameras,piont_num,2]
        point_pixels = point_pixels.long()
        point_pixels = torch.cat((point_pixels[:, :, 1].unsqueeze(-1), point_pixels[:, :, 0].unsqueeze(-1)),
                                    dim=-1)  # switch x and y
        point_pixels = point_pixels.clip(0, res - 1)
  
        sparse_imgs,hard_mask0s,hard_mask2s,inpaint_scale_factors = get_sparse_images\
            (point_pixels,colors,point_validation,hard_masks,save_img_path,view_num,res,point_size,edge_point_size,
                mask_ratio_thresh)

        surface_adapter_conditions = None
        if texture_gen_method in ('DDNM_inpaint', 'DDNM_sync_inpaint') and inpainter is not None and getattr(inpainter, 'surface_adapter', None) is not None:
            adapter_cfg = kwargs.get('surface_adapter', {}) or {}
            surface_adapter_conditions = build_surface_adapter_conditions(
                sparse_imgs,
                hard_mask2s,
                hard_masks,
                face_idxs,
                mesh_normalized_depths,
                f_normals,
                res,
                point_pixels=point_pixels,
                point_validation=point_validation,
                use_input_density=bool(adapter_cfg.get('use_input_density', True)),
                density_ball_radius_px=float(adapter_cfg.get('density_ball_radius_px', 3.0)),
            )

        # Pre-compute depth maps and c_prior – used by controlnet_depth inpainting
        # and also available for SD+ControlNet post-refinement (use_controlnet_depth).
        _need_depth = (
            texture_gen_method == 'controlnet_depth'
            or (kwargs.get('sd_refine', {}) or {}).get('use_controlnet_depth', False)
        )
        _need_c_prior = texture_gen_method == 'controlnet_depth'
        depth_maps_for_inpaint = None
        c_prior_for_inpaint = None
        if _need_depth:
            depth_maps_for_inpaint = torch.stack(
                [normalize_depth_for_surface_adapter(mesh_normalized_depths[i], hard_masks[i])
                 for i in range(view_num)], dim=0,
            )
            depth_maps_for_inpaint = torch.flip(depth_maps_for_inpaint, dims=[1])
        if _need_c_prior:
            c_prior_for_inpaint = compute_c_prior_dilated(
                sparse_imgs.float(),
                hard_mask2s[:, :1].float(),
                hard_masks.float().unsqueeze(1),
            )

        try:
            logger.info(f'project: {time.time()-start_project} s')
        except:
            pass
        # get dense img
        start_inpainting = time.time()
        # T5: allow partial cache — load existing views, only inpaint missing indices.
        exist_inpainted_multiview_imgs = False
        cached_views = [None] * view_num
        n_cached = 0
        for i in range(view_num):
            inpainted_img_path = os.path.join(save_img_path, f'{i}_inpainted.png')
            if os.path.exists(inpainted_img_path):
                cached_views[i] = load_CHW_RGB_img(inpainted_img_path).to(device)
                n_cached += 1
        if n_cached == view_num:
            exist_inpainted_multiview_imgs = True
            target = int((kwargs.get('surface_gather', {}) or {}).get('view_upsample_res', 0) or 0)
            if target <= 0:
                target = cached_views[0].shape[-1]
            resized = []
            for img in cached_views:
                if img.shape[-1] != target:
                    img = torch.nn.functional.interpolate(
                        img.unsqueeze(0), size=(target, target),
                        mode='bicubic', align_corners=False, antialias=True,
                    )[0].clamp(0, 1)
                resized.append(img)
            inpainted_images = torch.stack(resized, dim=0)
            try:
                logger.info(f'loaded existing inpainted views at {target}x{target}')
            except Exception:
                pass
        elif n_cached > 0:
            try:
                logger.info(f'partial inpaint cache: {n_cached}/{view_num} views present; will inpaint missing')
            except Exception:
                pass
            # Stash for merge after inpainting (handled below when not exist_inpainted).
            kwargs['_partial_cached_views'] = cached_views

        sync_ctx = None
        sync_cfg = None
        if texture_gen_method == 'DDNM_sync_inpaint' and not exist_inpainted_multiview_imgs:
            if crop_img:
                raise RuntimeError('DDNM_sync_inpaint currently requires crop_img=False.')
            from models.DDNM.sync_ddnm_inpainting import build_sync_context
            sync_cfg = kwargs.get('sync_ddnm', {}) or {}
            sync_ctx = build_sync_context(
                vertices, faces, f_normals, xatlas_dict, cams, base_dirs, res, glctx, sync_cfg,
            )

        if not exist_inpainted_multiview_imgs: # inpaint now
            inpainted_images = get_inpainted_images(
                sparse_imgs, hard_mask0s, hard_mask2s, save_img_path, inpainter, view_num,
                method=texture_gen_method,
                surface_adapter_conditions=surface_adapter_conditions,
                depth_maps=depth_maps_for_inpaint,
                c_prior=c_prior_for_inpaint,
                controlnet_cfg=kwargs.get('controlnet_inpaint', None),
                sync_ctx=sync_ctx,
                sync_cfg=sync_cfg,
            )
            # T5: restore any partially-cached views (inpainter may have overwritten them).
            partial = kwargs.pop('_partial_cached_views', None)
            if partial is not None:
                for i, cached in enumerate(partial):
                    if cached is None:
                        continue
                    img = cached
                    if img.shape[-1] != inpainted_images.shape[-1]:
                        img = torch.nn.functional.interpolate(
                            img.unsqueeze(0),
                            size=(inpainted_images.shape[-1], inpainted_images.shape[-1]),
                            mode='bicubic', align_corners=False, antialias=True,
                        )[0].clamp(0, 1)
                    inpainted_images[i] = img
                    save_CHW_RGB_img(
                        img.detach().cpu().numpy(),
                        os.path.join(save_img_path, f'{i}_inpainted.png'),
                    )

            try:
                logger.info(f'inpainting: {time.time() - start_inpainting} s')
            except:
                pass
        # # dilate the foreground of the images to avoid artifacts at the edge
        # inpainted_images_rgba = torch.cat([inpainted_images,hard_mask0s[:,:1,:,:]],dim=1) # N3HW, N3HW -> N4WH
        # inpainted_images_rgba = dilate_foreground(inpainted_images_rgba)
        # inpainted_images = inpainted_images[:,:3]
        # for i in range(view_num):
        #     # hard_mask0s: [view_num,3,res,res]
        #     inpainted_rgba = torch.cat([inpainted_images[i],hard_mask0s[i][0].unsqueeze(0)])
            
        #     save_CHW_RGBA_img( inpainted_rgba.cpu().numpy(), os.path.join(save_img_path, f'{i}.png'))

        # Optional: SD (or SD+ControlNet depth) low-strength post-refinement
        sd_refine_cfg = kwargs.get('sd_refine', None)
        if sd_refine_cfg is not None and sd_refine_cfg.get('enabled', False):
            print('[SD refine] running SD post-refinement on inpainted views …')
            inpainted_images = sd_refine_inpainted_views(
                inpainted_images, hard_mask0s, sd_refine_cfg, save_img_path,
                depth_maps=depth_maps_for_inpaint,
            )

    screen_splat_modes = {'screen_splat', 'screen_splat_edge', 'screen_splat_edge_conflict'}
    fusion_mode = kwargs.get('surface_fusion_mode', 'pixel_best')
    if fusion_mode in screen_splat_modes:
        if crop_img:
            raise RuntimeError('screen_splat surface_fusion_mode currently requires crop_img=False.')
        from pointdreamer.screen_splat_surface import screen_splat_fuse

        screen_splat_cfg = kwargs.get('screen_splat', {}) or {}
        mode = fusion_mode
        edge_weight_strength = float(screen_splat_cfg.get('edge_weight_strength', 0.0))
        conflict_tau = float(screen_splat_cfg.get('conflict_tau', 0.0))
        source_confidence = None
        confidence_power = float(screen_splat_cfg.get('confidence_power', 1.0))
        if bool(screen_splat_cfg.get('load_source_confidence', False)):
            confs = []
            for i in range(view_num):
                conf_path = os.path.join(save_img_path, f'{i}_confidence.png')
                if not os.path.exists(conf_path):
                    raise FileNotFoundError(f'Missing source confidence map: {conf_path}')
                conf = PIL.Image.open(conf_path).convert('L').resize((res, res), PIL.Image.Resampling.BICUBIC)
                conf_np = np.asarray(conf).astype(np.float32) / 255.0
                confs.append(torch.from_numpy(conf_np[None]).to(device).float().clamp_min(1e-4))
            source_confidence = torch.stack(confs, dim=0)
        if mode in {'screen_splat_edge', 'screen_splat_edge_conflict'}:
            edge_weight_strength = float(screen_splat_cfg.get('edge_weight_strength', 1.0))
        if mode == 'screen_splat_edge_conflict':
            conflict_tau = float(screen_splat_cfg.get('conflict_tau', 0.04))

        atlas_img, atlas_painted_mask = screen_splat_fuse(
            inpainted_images,
            vertices,
            faces,
            f_normals,
            xatlas_dict,
            cams,
            base_dirs,
            res,
            xatlas_texture_res,
            glctx,
            splat_radius=int(screen_splat_cfg.get('splat_radius', 1)),
            view_weight_power=float(screen_splat_cfg.get('view_weight_power', 1.5)),
            min_view_weight=float(screen_splat_cfg.get('min_view_weight', 0.02)),
            edge_weight_strength=edge_weight_strength,
            conflict_tau=conflict_tau,
            source_confidence=source_confidence,
            confidence_power=confidence_power,
            final_weight_power=float(screen_splat_cfg.get('final_weight_power', 1.0)),
        )
        try:
            logger.info(f'screen splat painted ratio: {atlas_painted_mask.float().mean().item():.6f}')
        except:
            pass
        return vertices, uvs, faces, mesh_tex_idx, atlas_img, mask

    if fusion_mode == 'surface_gather':
        if crop_img:
            raise RuntimeError('surface_gather surface_fusion_mode currently requires crop_img=False.')
        from pointdreamer.surface_gather import surface_gather_fuse
        from pointdreamer.screen_splat_surface import make_source_confidence

        gather_cfg = kwargs.get('surface_gather', {}) or {}
        source_confidence = None
        if bool(gather_cfg.get('load_source_confidence', False)):
            confs = []
            for i in range(view_num):
                conf_path = os.path.join(save_img_path, f'{i}_confidence.png')
                if not os.path.exists(conf_path):
                    raise FileNotFoundError(f'Missing source confidence map: {conf_path}')
                conf = PIL.Image.open(conf_path).convert('L').resize((res, res), PIL.Image.Resampling.BICUBIC)
                conf_np = np.asarray(conf).astype(np.float32) / 255.0
                confs.append(torch.from_numpy(conf_np[None]).to(device).float().clamp_min(1e-4))
            source_confidence = torch.stack(confs, dim=0)
        elif bool(gather_cfg.get('auto_source_confidence', False)):
            # T0: build confidence from inpainted views + sparse-color prior.
            unknown = (1.0 - hard_mask2s[:, :1].float())
            c_prior = compute_c_prior_dilated(
                sparse_imgs.float(),
                hard_mask2s[:, :1].float(),
                hard_masks.float().unsqueeze(1),
            )
            source_confidence = make_source_confidence(
                inpainted_images,
                c_prior=c_prior,
                unknown_mask=unknown,
                sharpness_strength=float(gather_cfg.get('confidence_sharpness', 0.5)),
                prior_tau=float(gather_cfg.get('confidence_prior_tau', 0.08)),
                known_preserve_tau=float(gather_cfg.get('confidence_known_preserve_tau', 0.0)),
                unknown_base=float(gather_cfg.get('confidence_unknown_base', 0.85)),
            )

        # Optional view upsample: DDNM stays at 256, but gather samples from higher-res views.
        gather_images = inpainted_images
        view_upsample_res = int(gather_cfg.get('view_upsample_res', 0) or 0)
        if view_upsample_res > 0 and view_upsample_res != gather_images.shape[-1]:
            gather_images = torch.nn.functional.interpolate(
                gather_images, size=(view_upsample_res, view_upsample_res),
                mode='bicubic', align_corners=False, antialias=True,
            ).clamp(0, 1)
            if source_confidence is not None:
                source_confidence = torch.nn.functional.interpolate(
                    source_confidence, size=(view_upsample_res, view_upsample_res),
                    mode='bilinear', align_corners=False,
                ).clamp_min(1e-4)
            try:
                logger.info(f'surface gather view upsample: {res} -> {view_upsample_res}')
            except Exception:
                pass

        return_diagnostics = bool(gather_cfg.get('return_diagnostics', False))
        gather_out = surface_gather_fuse(
            gather_images,
            vertices,
            faces,
            f_normals,
            xatlas_dict,
            cams,
            base_dirs,
            cam_res,
            mesh_normalized_depths,
            view_weight_power=float(gather_cfg.get('view_weight_power', 2.0)),
            min_view_weight=float(gather_cfg.get('min_view_weight', 0.02)),
            sharpen_power=float(gather_cfg.get('sharpen_power', 2.0)),
            conflict_tau=float(gather_cfg.get('conflict_tau', 0.04)),
            source_confidence=source_confidence,
            confidence_power=float(gather_cfg.get('confidence_power', 1.0)),
            depth_offset=float(gather_cfg.get('depth_offset', 0.0005)),
            use_nbf=bool(gather_cfg.get('use_nbf', True)),
            edge_dilate_kernels=gather_cfg.get('edge_dilate_kernels', edge_dilate_kernels),
            save_img_path=save_img_path,
            edge_weight_strength=float(gather_cfg.get('edge_weight_strength', 0.0)),
            soft_depth_tau=float(gather_cfg.get('soft_depth_tau', 0.0)),
            nbf_multilevel=bool(gather_cfg.get('nbf_multilevel', False)),
            input_xyz=coords if gather_cfg.get('anchor_mode', 'none') != 'none' else None,
            input_rgb=colors if gather_cfg.get('anchor_mode', 'none') != 'none' else None,
            anchor_mode=str(gather_cfg.get('anchor_mode', 'none')),
            anchor_alpha=float(gather_cfg.get('anchor_alpha', 0.0)),
            anchor_density_driven=bool(gather_cfg.get('anchor_density_driven', False)),
            anchor_k=int(gather_cfg.get('anchor_k', 8)),
            anchor_ball_radius=float(gather_cfg.get('anchor_ball_radius', 0.02)),
            anchor_d_tau=float(gather_cfg.get('anchor_d_tau', 0.02)),
            anchor_rho_tau=float(gather_cfg.get('anchor_rho_tau', 0.5)),
            anchor_sigma_tau=float(gather_cfg.get('anchor_sigma_tau', 0.15)),
            use_footprint=bool(gather_cfg.get('use_footprint', False)),
            footprint_power=float(gather_cfg.get('footprint_power', 1.0)),
            footprint_replace_cosine=bool(gather_cfg.get('footprint_replace_cosine', False)),
            uvs=uvs if bool(gather_cfg.get('use_footprint', False)) else None,
            mesh_tex_idx=mesh_tex_idx if bool(gather_cfg.get('use_footprint', False)) else None,
            return_diagnostics=return_diagnostics,
        )
        if return_diagnostics:
            atlas_img, atlas_painted_mask, gather_diag = gather_out
            if save_img_path is not None:
                import os as _os
                diag_dir = _os.path.join(save_img_path, 'gather_diagnostics')
                _os.makedirs(diag_dir, exist_ok=True)
                for key in ('recoverability', 'density_map', 'footprint_map'):
                    m = gather_diag.get(key)
                    if m is None:
                        continue
                    scale = m.max().clamp_min(1e-6)
                    vis = (m / scale).clamp(0, 1).unsqueeze(0).repeat(3, 1, 1)
                    save_CHW_RGB_img(vis.detach().cpu().numpy(), _os.path.join(diag_dir, f'{key}.png'))
        else:
            atlas_img, atlas_painted_mask = gather_out
        try:
            logger.info(f'surface gather painted ratio: {atlas_painted_mask.float().mean().item():.6f}')
        except:
            pass

        # Match classic unproject: fill texels / faces never seen by any view.
        # Import locally under aliased names to avoid shadowing function-scope names
        # used later in the unproject neighbor-fill path.
        if complete_unseen_by == 'neighbor':
            from pointdreamer.unproject import paint_invisible_areas_by_neighbors as _paint_neighbors
            to_inpaint_face_id = per_atlas_pixel_face_id[0][torch.logical_not(atlas_painted_mask)].unique()
            to_inpaint_face_id = to_inpaint_face_id[to_inpaint_face_id > -1]
            if len(to_inpaint_face_id) > 0:
                atlas_img = _paint_neighbors(
                    vertices, faces, uvs, mesh_tex_idx, to_inpaint_face_id,
                    atlas_img, atlas_painted_mask, use_atlas=True,
                )
        elif complete_unseen_by == 'unproject':
            from pointdreamer.unproject import dilate_atlas as _dilate_atlas
            atlas_img = _dilate_atlas(atlas_img, mask)

        # T4: optional point-anchored test-time refine after gather.
        opt_cfg = kwargs.get('point_anchor_optimize', {}) or {}
        if optimize_from is not None and optimize_from != 'None' and bool(opt_cfg.get('enabled', False)):
            eye_pos_t = torch.tensor(eye_positions).float().to(device)
            look_ats = torch.zeros((len(eye_positions), 3)).to(device)
            atlas_opt = atlas_img.permute(2, 0, 1).flip(1)
            atlas_opt, _ = optimize_color(
                atlas_opt, inpainted_images, vertices, faces, uvs,
                mesh_tex_idx, cams, eye_pos_t, look_ats, up_dirs,
                uv_centers, uv_scales, padding, inpaint_scale_factors, glctx,
                shrinked_per_view_per_pixel_visibility=None,
                sparse_imgs=sparse_imgs if bool(opt_cfg.get('use_sparse_supervision', True)) else None,
                known_masks=hard_mask2s[:, :1].float() if bool(opt_cfg.get('use_sparse_supervision', True)) else None,
                tv_weight=float(opt_cfg.get('tv_weight', 0.01)),
                known_weight=float(opt_cfg.get('known_weight', 2.0)),
                unknown_weight=float(opt_cfg.get('unknown_weight', 0.5)),
                lr=float(opt_cfg.get('lr', 0.05)),
                iterations=int(opt_cfg.get('iterations', 100)),
            )
            atlas_img = atlas_opt[0].flip(1).permute(1, 2, 0)

        # Flip to screen_splat on-disk orientation so models/ works with kaolin render.
        atlas_img = torch.flip(atlas_img, dims=[0])
        return vertices, uvs, faces, mesh_tex_idx, atlas_img, mask

    ''' Unproject inpainted 2D rendered images back to 3D'''
    start_unproject = time.time()
    complete_unseen_by_projection = (complete_unseen_by=='unproject')
    # When crop_img=False, get_rendered returns uv_centers=0 / uv_scales=2 / padding=0.
    # Passing those into unproject incorrectly triggers the crop-rescaling branch and warps UVs.
    # Pass None so unproject uses the plain NDC→[0,1] mapping.
    _uv_centers = uv_centers if crop_img else None
    _uv_scales = uv_scales if crop_img else None
    _padding = padding if crop_img else None
    _inpaint_scale_factors = inpaint_scale_factors if crop_img else None
    atlas_img,shrinked_per_view_per_pixel_visibility,point_view_ids,points_atlas_pixel_coord,points,atlas_painted_mask = \
    unproject(inpainted_images,vertices,f_normals,
                res,
                cams,cam_res,base_dirs,
                gb_pos,mask,per_atlas_pixel_face_id,
                _uv_centers,_uv_scales,_padding,_inpaint_scale_factors,
                mesh_normalized_depths,edge_dilate_kernels,save_img_path,complete_unseen_by_projection,
                fusion_mode=kwargs.get('surface_fusion_mode', 'pixel_best'),
                sample_mode=kwargs.get('surface_sample_mode', 'nearest'),
                agreement_temperature=kwargs.get('surface_agreement_temperature', 0.15),
                agreement_sigma=kwargs.get('surface_agreement_sigma', 0.08))
    # point_view_ids = torch.ones_like(point_view_ids).to(device)*-100.0 # use this to directly predicting colors by 3D optimization
    # 
    to_inpaint_face_id = per_atlas_pixel_face_id[0][torch.logical_not(atlas_painted_mask)].unique()
    to_inpaint_face_id = to_inpaint_face_id[to_inpaint_face_id>-1]
    ## Complete unseen areas that cannot be seen from any view
    if complete_unseen_by=='optimize':
        atlas_img = paint_invisible_areas_by_optimize(atlas_img,points,points_atlas_pixel_coord,point_view_ids,input_xyz=coords,input_rgb=colors)
        atlas_img = dilate_atlas(atlas_img,mask)
    elif complete_unseen_by =='neighbor':
        use_atlas = True
        if not use_atlas:
            subdivided_vertices,subdivided_faces,subdevided_vert_colors = paint_invisible_areas_by_neighbors(
            vertices,faces,uvs,mesh_tex_idx,to_inpaint_face_id,atlas_img, atlas_painted_mask,use_atlas=False)
            mesh = trimesh.Trimesh(
                vertices=subdivided_vertices.cpu().numpy(), 
                faces=subdivided_faces.cpu().numpy(), 
                vertex_colors=subdevided_vert_colors.cpu().numpy(),
            )
            mesh.export('subdivided.obj', 'obj')
            return
        else:
            atlas_img = paint_invisible_areas_by_neighbors(
                vertices,faces,uvs,mesh_tex_idx,to_inpaint_face_id,atlas_img, atlas_painted_mask,use_atlas=True)
   
    elif complete_unseen_by=='unproject':
        atlas_img = dilate_atlas(atlas_img,mask)    

    try:
        logger.info(f'unporject before optimize: {time.time() - start_unproject} s')
    except:
        pass
    
    ## further optimize the result 
    if optimize_from is not None:
        start_optimzie = time.time()
        if optimize_from != 'None':
            # print('1. atlas_img.shape',atlas_img.shape) # [res,res,3]
            eye_positions = torch.tensor(eye_positions).float().to(device)
            # up_dirs = torch.tensor(up_dirs).float().to(device)
            look_ats = torch.zeros((len(eye_positions), 3)).to(device)
            atlas_img = atlas_img.permute(2, 0, 1).flip(1)  # [3,res,res]

            if optimize_from == 'scratch':
                init_atlas = None
                shrinked_per_view_per_pixel_visibility = None
            elif optimize_from == 'naive': # naive:
                init_atlas = atlas_img
                shrinked_per_view_per_pixel_visibility = None
            elif optimize_from == 'ours':
                init_atlas = atlas_img


            opt_cfg = kwargs.get('point_anchor_optimize', {}) or {}
            use_sparse = bool(opt_cfg.get('use_sparse_supervision', False)) or bool(opt_cfg.get('enabled', False))
            atlas_img, final_render_result = optimize_color(
                init_atlas, inpainted_images, vertices, faces, uvs,
                mesh_tex_idx, cams, eye_positions, look_ats, up_dirs,
                uv_centers, uv_scales, padding, inpaint_scale_factors,
                glctx,
                shrinked_per_view_per_pixel_visibility=shrinked_per_view_per_pixel_visibility,
                sparse_imgs=sparse_imgs if use_sparse else None,
                known_masks=hard_mask2s[:, :1].float() if use_sparse else None,
                tv_weight=float(opt_cfg.get('tv_weight', 0.0)),
                known_weight=float(opt_cfg.get('known_weight', 1.0)),
                unknown_weight=float(opt_cfg.get('unknown_weight', 1.0)),
            )  # [1,3,res,res], # [view_num,3,res,res]
            atlas_img = atlas_img[0].flip(1).permute(1, 2, 0)  # [res,res,3],
            # for i in range(view_num):
            #     save_CHW_RGB_img(final_render_result[i].detach().cpu().numpy(),
            #                         os.path.join(root_path, 'meshes', cls_id, name, 'models',
            #                                     f'final_render_result_{i}.png'))

            # print('2. atlas_img.shape', atlas_img.shape)
        try:
            logger.info(f' optimize: {time.time() - start_optimzie} s')
        except:
            pass

    try:
        logger.info(f'unproject: {time.time() - start_unproject} s')
    except:
        pass

    return vertices,uvs,faces,mesh_tex_idx,atlas_img,mask
    

        

    
    




TEXTURE_EXPORT_RESAMPLE = {
    'nearest': PIL.Image.Resampling.NEAREST,
    'box': PIL.Image.Resampling.BOX,
    'bilinear': PIL.Image.Resampling.BILINEAR,
    'hamming': PIL.Image.Resampling.HAMMING,
    'bicubic': PIL.Image.Resampling.BICUBIC,
    'lanczos': PIL.Image.Resampling.LANCZOS,
}


def _texture_resample_mode(name):
    key = str(name or 'bicubic').lower()
    if key not in TEXTURE_EXPORT_RESAMPLE:
        raise ValueError(f'Unknown texture_export_resample={name}. Choices: {sorted(TEXTURE_EXPORT_RESAMPLE)}')
    return TEXTURE_EXPORT_RESAMPLE[key]


def save_textured_mesh(
        vertices,uvs,faces,mesh_tex_idx,atlas_img,mask,output_root_path,
        texture_export_resolution=None, texture_export_resample='bicubic'):
    '''
    atlas_image: [res,res,3]
    mask: [1,res,res,1], bool
    '''

    # save mesh
    savemeshtes2(
        vertices.data.cpu().numpy(), # pointnp_px3
        uvs.data.cpu().numpy(), # tcoords_px2
        faces.data.cpu().numpy(), # facenp_fx3
        mesh_tex_idx.data.cpu().numpy(), # facetex_fx3

        os.path.join(output_root_path, 'models', 'model_normalized.obj') # fname
    )

    # save texture image

    # tex_map = atlas_img_visibility
    lo, hi = (0, 1)
    tex_map = atlas_img
    img = np.asarray(tex_map.data.cpu().numpy(), dtype=np.float32)
    img = (img - lo) * (255 / (hi - lo))
    # dilate_mask = mask[0] # from [1,res,res,1] to [1,res,res]
    # # dilate_mask = dilate_mask.detach().cpu().numpy()
    # img *= dilate_mask.detach().cpu().numpy()  # added by PointDreamer author, necessary to enable later dialate
    # img = img.clip(0, 255)
    # dilate_mask = np.sum(img.astype(float), axis=-1,
    #                 keepdims=True)  # mask = np.sum(img.astype(np.float), axis=-1, keepdims=True)
    # dilate_mask = (dilate_mask <= 3.0).astype(float)  # mask = (mask <= 3.0).astype(np.float)
    # kernel = np.ones((3, 3), 'uint8')
    # dilate_img = cv2.dilate(img, kernel, iterations=1)  # without this, some faces will have edges with wrong colors
    # img = img * (1 - dilate_mask) + dilate_img * dilate_mask
    img = img.clip(0, 255).astype(np.uint8)

    export_resolution = None
    if texture_export_resolution is not None:
        export_resolution = int(texture_export_resolution)
        if export_resolution <= 0:
            export_resolution = None
    if export_resolution is not None and img.shape[:2] != (export_resolution, export_resolution):
        PIL.Image.fromarray(np.ascontiguousarray(img[::-1, :, :]), 'RGB').save(
            os.path.join(output_root_path, 'models', 'model_normalized_before_mipmap.png'))
        resample = _texture_resample_mode(texture_export_resample)
        img = np.asarray(
            PIL.Image.fromarray(np.ascontiguousarray(img), 'RGB').resize(
                (export_resolution, export_resolution), resample
            ),
            dtype=np.uint8,
        )

    print('img.shape',img.shape)
    PIL.Image.fromarray(np.ascontiguousarray(img[::-1, :, :]), 'RGB').save(
        os.path.join(output_root_path, 'models', 'model_normalized.png'))
    
    # Also save atlas without background
    cat_mask = (mask[0].long()*255).detach().cpu().numpy().astype(np.uint8) # from [1,res,res,1] to [res,res,1]
    if export_resolution is not None and cat_mask.shape[:2] != (export_resolution, export_resolution):
        cat_mask = np.asarray(
            PIL.Image.fromarray(cat_mask[:, :, 0], 'L').resize(
                (export_resolution, export_resolution), PIL.Image.Resampling.NEAREST
            ),
            dtype=np.uint8,
        )[:, :, None]
    rgba_atlas_img = np.concatenate([img,cat_mask],axis=-1)
    PIL.Image.fromarray(np.ascontiguousarray(rgba_atlas_img[::-1, :, :]), 'RGBA').save(
        os.path.join(output_root_path, 'others', 'atlas_wo_background.png'))


def export_viewer_compatible_mesh(output_root_path):
    src_models = os.path.join(output_root_path, 'models')
    dst_models = os.path.join(output_root_path, 'models_viewerCompat')
    os.makedirs(dst_models, exist_ok=True)
    for name in ['model_normalized.obj', 'model_normalized.mtl']:
        shutil.copy2(os.path.join(src_models, name), os.path.join(dst_models, name))
    texture = PIL.Image.open(os.path.join(src_models, 'model_normalized.png')).convert('RGB')
    flipped = np.flipud(np.asarray(texture)).copy()
    PIL.Image.fromarray(flipped, 'RGB').save(os.path.join(dst_models, 'model_normalized.png'))
    


def prepare(cfg_file):
    
    torch.backends.cudnn.benchmark = True
    # load cfg
    cfg_txt = open(cfg_file, "r").read()
    cfg = Munch.fromDict(yaml.safe_load(cfg_txt))

    # create logger
    logger=get_logger(os.path.join(cfg.output_path,f'{datetime.datetime.now().strftime("%Y.%m.%d.%H.%M.%S")}_log.log'))

    # load inpainter
    inpainter = None
    if cfg.texture_gen_method in ('DDNM_inpaint', 'DDNM_sync_inpaint'):
        logger.info('Loading inpainter...')
        from models.DDNM.ddnm_inpainting import Inpainter
        surface_adapter_cfg = cfg.get('surface_adapter', None)
        adapter_checkpoint = None
        adapter_config = 'configs/surface_texture_adapter.yaml'
        adapter_strength = 1.0
        if surface_adapter_cfg is not None and surface_adapter_cfg.get('enabled', False):
            adapter_checkpoint = surface_adapter_cfg.get('checkpoint', None)
            adapter_config = surface_adapter_cfg.get('config', adapter_config)
            adapter_strength = surface_adapter_cfg.get('strength', adapter_strength)
            logger.info(f'Loading SurfaceTextureAdapter: {adapter_checkpoint}')

        inpainter = Inpainter(
            device,
            adapter_checkpoint=adapter_checkpoint,
            adapter_config=adapter_config,
            adapter_strength=adapter_strength,
        )
        logger.info('inpainter loaded')
    
    # load cameras
    cams,base_dirs,eye_positions,up_dirs = create_cameras(num_views=cfg.view_num,
                                            distribution = cfg.camera_distribution,
                                                distance =1.6,res =cfg.cam_res,device= device)
    _, cam_RTs = get_cam_Ks_RTs_from_locations(eye_positions)
    cam_RTs = torch.tensor(cam_RTs, device=device).float()

    refine_res = 512
    cam_K = np.array([
        [560.0, 0, 256, ],
        [0, 560, 256, ],
        [0, 0, 1, ],
    ])
    cam_K *= refine_res / 512
    cam_K[2, 2] = 1.0
    camera_info = {
        'cams':cams,
        'base_dirs':base_dirs,
        'eye_positions':eye_positions,
        'up_dirs':up_dirs,
        'cam_RTs':cam_RTs,
        'cam_K':cam_K
    }
    logger.info('Loading POCO...')
    POCO_net = create_POCO_network(POCO_config)
    
    return cfg,inpainter, POCO_net, camera_info, logger


def recon_one_textured_mesh(cfg,inpainter,POCO_net,camera_info,pc_file,name):
    # makd dirs
    output_path = cfg.output_path
    untextured_mesh_path = os.path.join(output_path,name,'geo')
    xatlas_save_file = os.path.join(output_path,name, 'geo',f'xatlas_{cfg.xatlas_texture_res}.pth')
    os.makedirs(untextured_mesh_path,exist_ok=True)
    os.makedirs(os.path.join(output_path,name,'models'),exist_ok=True)
    os.makedirs(os.path.join(output_path,name,'geo'),exist_ok=True)
    os.makedirs(os.path.join(output_path,name,'others'),exist_ok=True)

    # load input colored pc and normalize
    xyz,rgb = read_ply_xyzrgb(pc_file)
    # Analysis-only escape hatch for the input-density study: POCO still sees a 30k
    # subsample so geometry matches the benchmark, while colorization keeps every point.
    geo_subsample = int(cfg.get('geo_input_subsample', 0) or 0)
    geo_xyz_override = None
    if len(xyz) > 30000:
        if geo_subsample <= 0:
            print(len(xyz))
            print(f"Point number > 30000! ({len(xyz)} points)({pc_file}) \n Please try uniformly subsampling the input point cloud first")
            raise NotImplementedError
        rng = np.random.default_rng(0)
        geo_xyz_override = xyz[rng.choice(len(xyz), size=geo_subsample, replace=False)]
    xyz = torch.tensor(xyz).float().to(device)
    rgb = torch.tensor(rgb).float().to(device) /255.0
    vertices_min = xyz.min(0)[0]
    vertices_max = xyz.max(0)[0]
    xyz -= (vertices_max + vertices_min) / 2.
    xyz /= (vertices_max - vertices_min).max()
    if geo_xyz_override is not None:
        geo_xyz_override = torch.tensor(geo_xyz_override).float().to(device)
        geo_xyz_override -= (vertices_max + vertices_min) / 2.
        geo_xyz_override /= (vertices_max - vertices_min).max()

    # save input colored pc
    save_colored_pc_ply(xyz.detach().cpu().numpy(),rgb.detach().cpu().numpy(),
                        os.path.join(output_path,name,'input_pc.ply'))


    # Get Geometry
    load_exist_geo = True
    all_start = time.time()
    start = time.time()
    possible_geo_path = pc_file.replace('.ply','_untextured_mesh.obj')
    # print(os.path.exists(possible_geo_path),possible_geo_path)
    if load_exist_geo:
        if os.path.exists(possible_geo_path):
            mesh = kal.io.obj.import_mesh(possible_geo_path)
            vertices = mesh.vertices.to(device)
            faces = mesh.faces.to(device).long()
            vertices -= (vertices_max + vertices_min) / 2.
            vertices /= (vertices_max - vertices_min).max()
        else:
            logger.info('Get Geometry by POCO...')
            untextured_mesh_file = os.path.join(untextured_mesh_path,name+'_untextured','models','model_normalized.obj')
            if os.path.exists(untextured_mesh_file):
                mesh = kal.io.obj.import_mesh(untextured_mesh_file)
                vertices = mesh.vertices.to(device)
                faces = mesh.faces.to(device).long()
            else:
                load_exist_geo = False
    if not load_exist_geo:
        if cfg.geo_from == 'SPR':
            vertices,faces,_ = recon_one_shape_SPR(xyz.detach().cpu().numpy(),
                                                   rgb.detach().cpu().numpy(),
                                                   simplify_face_num=10000)
            vertices = torch.tensor(vertices).float().to(device).contiguous()
            faces = torch.tensor(faces).to(device).long().contiguous()
        else:  # POCO
            poco_xyz = xyz if geo_xyz_override is None else geo_xyz_override
            vertices,faces = POCO_get_geo(POCO_config,poco_xyz,POCO_net,
                                          savedir_mesh_root = untextured_mesh_path, 
                                          object_name=name+'_untextured',
                                          is_noisy=cfg.input_already_noisy)

    f_normals = kal.ops.mesh.face_normals(face_vertices=vertices[faces].unsqueeze(0), unit=True)[0] # [ F, 3]
    logger.info(f'Get Geometry time: {time.time()-start} s by {cfg.geo_from}')
          
    # un unwrapping
    start = time.time()
    logger.info('UV Unwrapping by xatlas...')
    load_exist_xatlas = True
    if load_exist_xatlas:
        if os.path.exists(xatlas_save_file):  # load
            try:
                xatlas_dict = torch.load(xatlas_save_file)
                logger.info('Existing xatlas data loaded')
            except:
                load_exist_xatlas = False
        else:
            load_exist_xatlas = False
    
    if not load_exist_xatlas:  # calculate and save
        logger.info('Conducting UV Unwrapping...')
        uvs, mesh_tex_idx, gb_pos, mask,per_atlas_pixel_face_id = xatlas_uvmap_w_face_id(
            glctx, vertices, faces, resolution=cfg.xatlas_texture_res)
        import kiui

        xatlas_dict = {'uvs': uvs, 'mesh_tex_idx': mesh_tex_idx, 'gb_pos': gb_pos, 
                       'mask': mask,'per_atlas_pixel_face_id':per_atlas_pixel_face_id}
        # os.makedirs(os.path.dirname(xatlas_save_path), exist_ok=True)
        torch.save(xatlas_dict, xatlas_save_file)
    logger.info(f'xatlas time: {time.time()-start} s')
          
    # generate texture by PointDreamer
    # Free POCO and other GPU tensors before heavy inpainting to maximise VRAM
    if POCO_net is not None:
        POCO_net.cpu()
    torch.cuda.empty_cache()
    
    # T5: per-object adaptive view placement (rebuild camera_info when enabled).
    adaptive_cfg = cfg.get('adaptive_views', None) or {}
    if bool(adaptive_cfg.get('enabled', False)):
        from pointdreamer.adaptive_views import select_adaptive_views
        eyes = select_adaptive_views(
            xyz, rgb,
            n_base=int(adaptive_cfg.get('n_base', cfg.view_num)),
            n_extra=int(adaptive_cfg.get('n_extra', 4)),
            n_candidates=int(adaptive_cfg.get('n_candidates', 64)),
            distance=float(adaptive_cfg.get('distance', 1.6)),
        )
        cams, base_dirs, eye_positions, up_dirs = create_cameras_from_eyes(
            eyes, res=cfg.cam_res, device=device,
        )
        _, cam_RTs = get_cam_Ks_RTs_from_locations(eye_positions)
        cam_RTs = torch.tensor(cam_RTs, device=device).float()
        camera_info = {
            'cams': cams,
            'base_dirs': base_dirs,
            'eye_positions': eye_positions,
            'up_dirs': up_dirs,
            'cam_RTs': cam_RTs,
            'cam_K': camera_info['cam_K'],
        }
        cfg.view_num = len(eyes)
        logger.info(f'adaptive views: using {len(eyes)} cameras for {name}')

    logger.info('Generate texture by PointDreamer...')
    start = time.time()
    vertices,uvs,faces,mesh_tex_idx,atlas_img,mask = colorize_one_mesh(xyz,rgb,vertices,faces,f_normals,
                                                                       
                                                                       xatlas_dict,
                                                                      
                                                                       camera_info,
                                                                       inpainter=inpainter,
                                                                       save_img_path = os.path.join(output_path,name,'others'),
                                                                       device=device,logger=None,glctx=glctx,**cfg)
    logger.info(f'generate texture time: {time.time()-start} s')
    
    mesh_output_path = os.path.join(output_path,name)
    save_textured_mesh(
        vertices,uvs,faces,mesh_tex_idx,atlas_img,mask,mesh_output_path,
        texture_export_resolution=cfg.get('texture_export_resolution', None),
        texture_export_resample=cfg.get('texture_export_resample', 'bicubic'),
    )
    if cfg.get('export_viewer_compatible', False):
        export_viewer_compatible_mesh(mesh_output_path)
    logger.info(f'total time: {time.time()-all_start} s')
    # # save glb
    # from utils.mesh import Mesh
    # mesh = Mesh.load(os.path.join(output_path,name,'models','model_normalized.obj'), bound=1.0, front_dir="+z")
    # # mesh_path_glb = tempfile.NamedTemporaryFile(suffix=f"", delete=False).name
    # mesh_path_glb = os.path.join(output_path,name,'model.glb')
    # mesh.write(mesh_path_glb)


if __name__ == '__main__':
    parser = argparse.ArgumentParser("PointDreamer")
    parser.add_argument("--config", type=str, help="path to config file",default='configs/default.yaml')
    parser.add_argument("--pc_file", type=str, help="path to input point cloud file",default ='dataset/demo_data/clock.ply')
    args = parser.parse_args()
    cfg_file = args.config
    cfg,inpainter,POCO_net,camera_info,logger = prepare(cfg_file)
    
    if args.pc_file.endswith('.ply'):
        pc_files = [args.pc_file]
    else:
        pc_root_path = args.pc_file
        pc_files = os.listdir(pc_root_path)
        pc_files = [os.path.join(pc_root_path,i) for i in pc_files if i.endswith('.ply')]
        

    for pc_file in tqdm(pc_files):
        name = os.path.basename(pc_file).split('.ply')[0] + '_' + os.path.basename(cfg_file).split('.')[0]

        os.makedirs(os.path.join(cfg.output_path,name),exist_ok=True)
        shutil.copy(cfg_file,os.path.join(cfg.output_path,name,'config.yaml'))
        logger.info(f'Start Recon {pc_file}...')
        recon_one_textured_mesh(cfg,inpainter,POCO_net,camera_info, pc_file,name)

    '''
    Example usage:
    python demo.py --config configs/default.yaml --pc_file dataset/demo_data/clock.ply
    python demo.py --config configs/default.yaml --pc_file dataset/demo_data
    python demo.py --config configs/default.yaml --pc_file dataset/sparse_data

    python demo.py --config configs/noisy.yaml --pc_file dataset/noisy_data

    
    python demo.py --config configs/default.yaml --pc_file dataset/NBF_demo_data
    python demo.py --config configs/wo_NBF.yaml --pc_file dataset/NBF_demo_data



       '''


    
