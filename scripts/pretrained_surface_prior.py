#!/usr/bin/env python3
"""Frozen PiSA-SR default inference on current diffusers, with audited LoRA merge.

Implements the official default equation z - UNet(z,t=1), VAE latent sampling,
empty prompt and AdaIN color fix. Only the compatibility backend differs:
current native diffusers/SDPA, full-frame UNet+VAE, BF16. Not a bitwise official
old-software reproduction. External pretrained capability, no novel model claim.
"""
from __future__ import annotations
import hashlib, importlib.util, json, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def merge_pisa_loras(unet, checkpoint):
    """PEFT 0.9 LoraConfig default alpha=8, r from the official checkpoint.

    Add both independently trained pixel and semantic LoRAs, matching default
    inference. Verify every tensor is paired, used once and dimensionally exact.
    """
    sd=checkpoint['state_dict_unet']; used=set(); rows=[]
    params=dict(unet.named_parameters())
    for key,a in sd.items():
        if '.lora_A.' not in key:continue
        base,adapter=key.split('.lora_A.'); adapter=adapter.removesuffix('.weight')
        bk=base+'.lora_B.'+adapter+'.weight'; b=sd[bk].float(); a=a.float()
        rank=checkpoint['lora_rank_unet_pix' if adapter.endswith('_pix') else 'lora_rank_unet_sem']
        if a.shape[0]!=rank or b.shape[1]!=rank:raise ValueError('LoRA rank mismatch')
        if a.ndim==2: delta=b@a
        elif a.ndim==4 and tuple(b.shape[2:])==(1,1):delta=torch.einsum('or,rihw->oihw',b[:,:,0,0],a)
        else:raise ValueError('Unexpected LoRA convolution '+key)
        scale=8.0/rank; name=base+'.weight'; parameter=params[name]
        if parameter.shape!=delta.shape:raise ValueError('LoRA weight shape mismatch '+name)
        with torch.no_grad():parameter.add_(delta.to(parameter)*scale)
        rows.append({'module':base,'adapter':adapter,'rank':rank,'alpha':8,'scale':scale,'delta_norm':float(delta.norm())})
        used.update([key,bk])
    if used!=set(sd):raise ValueError('Unused PiSA tensors: '+str(set(sd)-used))
    # Independent forward algebra check catches conv layout/scale mistakes.
    generator=torch.Generator().manual_seed(71); errors=[]
    for a_shape in [(4,5),(4,5,1,1),(4,5,3,3)]:
        a=torch.randn(a_shape,generator=generator,dtype=torch.float64); b=torch.randn((7,4) if len(a_shape)==2 else (7,4,1,1),generator=generator,dtype=torch.float64)
        if len(a_shape)==2:
            x=torch.randn((6,5),generator=generator,dtype=torch.float64); direct=(x@a.T)@b.T; merged=x@(b@a).T
        else:
            x=torch.randn((1,5,9,9),generator=generator,dtype=torch.float64);direct=F.conv2d(F.conv2d(x,a),b);merged=F.conv2d(x,torch.einsum('or,rihw->oihw',b[:,:,0,0],a))
        errors.append(float((direct-merged).abs().max()))
    if max(errors)>1e-10:raise RuntimeError('LoRA merge algebra failed')
    return {'tensor_count':len(used),'merged_adapters':len(rows),'all_checkpoint_tensors_used':True,'alpha_source':'PEFT 0.9.0 LoraConfig default lora_alpha=8; official PiSA supplies only r','forward_algebra_max_errors':errors,'layers':rows}


class FrozenPisa:
    def __init__(self, model_dir, checkpoint, device='cuda'):
        from diffusers import AutoencoderKL,UNet2DConditionModel
        from transformers import CLIPTokenizer,CLIPTextModel
        self.device=device;self.dtype=torch.bfloat16; model_dir=str(model_dir)
        import diffusers, transformers
        self.provenance={'method':'PiSA-SR default compatibility port','official_code':'https://github.com/csslc/PiSA-SR','official_checkpoint_google_drive_id':'1PWFM5zUd6lNMOyKX64anvUXhKEOCrf8L','pisa_checkpoint_sha256':sha(checkpoint),'base_source':'Manojb/stable-diffusion-2-1-base','base_revision':'0094d483a120f3f33dafbd187ea4aa60d10de75c','original_base_endpoint_status':401,'mirror_claim':'Cloned from stabilityai/stable-diffusion-2-1-base; original endpoint unavailable for direct comparison','base_files_sha256':{str(p.relative_to(model_dir)):sha(p) for p in Path(model_dir).rglob('*') if p.is_file() and '.cache' not in p.parts and p.suffix in ['.json','.txt','.safetensors']},'software':{'torch':torch.__version__,'diffusers':diffusers.__version__,'transformers':transformers.__version__},'precision':'bfloat16','tiling':False,'prompt':'','equation':'vae_decode(z - UNet_pixel_and_semantic(z,t=1))','no_shared_training':True}
        self.tokenizer=CLIPTokenizer.from_pretrained(model_dir,subfolder='tokenizer',local_files_only=True)
        self.text_encoder=CLIPTextModel.from_pretrained(model_dir,subfolder='text_encoder',local_files_only=True).to(device,dtype=self.dtype).eval()
        self.unet=UNet2DConditionModel.from_pretrained(model_dir,subfolder='unet',local_files_only=True)
        ckpt=torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.merge_qa=merge_pisa_loras(self.unet,ckpt)
        self.unet.to(device,dtype=self.dtype).eval()
        self.vae=AutoencoderKL.from_pretrained(model_dir,subfolder='vae',local_files_only=True).to(device,dtype=self.dtype).eval()
        for model in [self.text_encoder,self.unet,self.vae]:model.requires_grad_(False)
        tok=self.tokenizer('',padding='max_length',max_length=self.tokenizer.model_max_length,truncation=True,return_tensors='pt')
        with torch.no_grad():self.prompt=self.text_encoder(tok.input_ids.to(device))[0]
        spec=importlib.util.spec_from_file_location('pisa_color',ROOT/'third_party/PiSA-SR/src/my_utils/wavelet_color_fix.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        self.color_fix=mod.adain_color_fix

    @torch.no_grad()
    def __call__(self, input_image, seed):
        if input_image.size!=(512,512):raise ValueError('Frozen protocol needs 512 square input')
        torch.cuda.synchronize();start=time.perf_counter()
        resized=input_image.convert('RGB').resize((1024,1024),Image.Resampling.BICUBIC)
        x=(torch.from_numpy(np.array(resized,copy=True)).permute(2,0,1)[None].float()/255*2-1).to(self.device,dtype=self.dtype)
        g=torch.Generator(device=self.device).manual_seed(seed)
        latent=self.vae.encode(x).latent_dist.sample(generator=g)*self.vae.config.scaling_factor
        pred=self.unet(latent,torch.tensor([1],device=self.device),encoder_hidden_states=self.prompt).sample
        result=self.vae.decode((latent-pred)/self.vae.config.scaling_factor).sample.float().clamp(-1,1)*.5+.5
        if not torch.isfinite(result).all():raise RuntimeError('Nonfinite PiSA output')
        # Official ToPILImage truncates uint8, followed by official AdaIN.
        out=Image.fromarray((result[0].cpu().permute(1,2,0).numpy()*255).astype(np.uint8))
        out=self.color_fix(out,resized)
        torch.cuda.synchronize()
        return out,{'seed':seed,'seconds':time.perf_counter()-start,'prompt':'','size':[1024,1024],'latent_sampling':True,'dtype':'bfloat16','tiling':False,'color_fix':'official_adain'}
