"""Masked color, perceptual and gradient losses for texture training."""
import torch


def masked_l1(prediction, target, valid):
    if valid.sum() == 0:
        raise ValueError('No valid supervision pixels')
    return ((prediction-target).abs()*valid).sum()/(3*valid.sum())

def masked_perceptual(perceptual, prediction, target, valid):
    if valid.sum() == 0:
        raise ValueError('No valid perceptual supervision')
    original = perceptual.spatial
    try:
        perceptual.spatial = True
        error = perceptual(torch.where(valid, prediction, .5)*2-1,
                           torch.where(valid, target, .5)*2-1)
    finally:
        perceptual.spatial = original
    return (error*valid).sum()/valid.sum()

def edge_l1(prediction, target, horizontal, vertical):
    total = prediction.new_zeros(())
    for dim, mask in ((3, horizontal), (2, vertical)):
        error = (prediction.diff(dim=dim)-target.diff(dim=dim)).abs()
        total = total + (error*mask).sum()/(3*mask.sum().clamp_min(1))
    return total/2
