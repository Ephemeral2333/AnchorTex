"""Differentiable view sampling of native UV patches, for training only."""
import torch
import torch.nn.functional as F


@torch.no_grad()
def view_maps(path, cameras, context):
    import kaolin as kal
    import nvdiffrast.torch as dr
    mesh = kal.io.obj.import_mesh(str(path), with_materials=True)
    if len(mesh.materials) != 1 or (mesh.face_uvs_idx < 0).any():
        raise ValueError('Expected a single fully textured UV mesh')
    vertices = mesh.vertices.cuda()
    low, high = vertices.min(0).values, vertices.max(0).values
    vertices = (vertices-(low+high)/2)/(high-low).max()
    clip = torch.cat([F.pad(cam.transform(vertices[None]), (0, 1), value=1.) for cam in cameras])
    raster, _ = dr.rasterize(context, clip.contiguous(), mesh.faces.cuda().int(),
                           resolution=[cameras[0].height, cameras[0].width], grad_db=False)
    uv, _ = dr.interpolate(mesh.uvs[None].cuda(), raster, mesh.face_uvs_idx.cuda().int())
    grid = uv.remainder(1)*2-1
    # Kaolin flips OBJ V; training tensors instead store bottom-up texture rows.
    grid[..., 1] = -grid[..., 1]
    return grid.flip(1), (raster[..., 3] > 0).flip(1)[:, None]


def sample_texture(texture, grid):
    if texture.ndim != 4 or grid.ndim != 4 or grid.shape[-1] != 2:
        raise ValueError('Expected NCHW texture and NHW2 view grid')
    if texture.shape[0] == 1: texture = texture.expand(len(grid), -1, -1, -1)
    return F.grid_sample(texture, grid, mode='bilinear', align_corners=False, padding_mode='border')


def patch_grid(grid, x, y, atlas_size=1024, patch_size=192):
    if not (0 <= x <= atlas_size-patch_size and 0 <= y <= atlas_size-patch_size):
        raise ValueError('Patch lies outside atlas')
    local = ((grid+1)*(atlas_size/2)-grid.new_tensor([x, y]))*(2/patch_size)-1
    valid = (local.abs() <= 1-1/patch_size).all(-1).unsqueeze(-3)
    return local, valid


def training_crop(pair, views, centers, rng):
    index = int(rng.choice(centers))
    resolution = views['grid'].shape[1]
    view, pixel = divmod(index, resolution*resolution)
    row, col = divmod(pixel, resolution)
    u, v = ((views['grid'][view, row, col]+1)*512).tolist()
    x, y = [max(0, min(832, int(value)-96+rng.randrange(-32, 33))) for value in (u, v)]
    top, left = [max(0, min(resolution-192, value-96)) for value in (row, col)]
    batch = {}
    for key in ('input', 'target', 'valid', 'horizontal', 'vertical'):
        height, width = (191 if key == 'vertical' else 192), (191 if key == 'horizontal' else 192)
        batch[key] = pair[key][:, y:y+height, x:x+width]
    grid = views['grid'][view, top:top+192, left:left+192]
    batch['view_grid'], inside = patch_grid(grid, x, y)
    batch['view_target'] = views['target'][view, :, top:top+192, left:left+192].float()
    batch['view_valid'] = inside & views['valid'][view, :, top:top+192, left:left+192]
    if not batch['view_valid'].any(): raise ValueError('Empty rendered training crop')
    return batch
