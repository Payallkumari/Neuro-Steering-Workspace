import torch
from src.interventions import normalize, contrastive_direction, random_matched_direction

def test_normalize_unit_norm():
    v=normalize(torch.tensor([3.,4.])); assert torch.allclose(v.norm(),torch.tensor(1.0))

def test_contrastive_direction():
    v=contrastive_direction(torch.tensor([2.,0.]),torch.tensor([1.,0.])); assert torch.allclose(v,torch.tensor([1.,0.]))

def test_random_matched_direction_is_normalized():
    v=random_matched_direction(torch.tensor([1.,2.,3.]),42); assert v.shape==(3,); assert torch.allclose(v.norm(),torch.tensor(1.0),atol=1e-6)
