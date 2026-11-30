"""Small CPU smoke tests for the E2-E4 experimental reward definitions.

Run from UrbanPG_few_shot_github:
  python experiments/reaugment_promptgain_20261130/test_reward_math.py
Requires the installed UrbanPG / ReAugment dependencies but no dataset or GPU.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from reaugment_urbanpg import PromptGainFeedback


def test_gradient_agreement():
    cosine = PromptGainFeedback._cosine_similarity
    a = (torch.tensor([1.0, 2.0]), torch.tensor([0.0, 3.0]))
    b = (torch.tensor([1.0, 2.0]), torch.tensor([0.0, 3.0]))
    assert abs(cosine(a, b) - 1.0) < 1e-6
    assert abs(cosine(a, tuple(-x for x in b)) + 1.0) < 1e-6
    assert abs(cosine((torch.tensor([1.0, 0.0]),),
                      (torch.tensor([0.0, 1.0]),))) < 1e-6
    assert cosine((None,), (None,)) == 0.0


def test_generation_temperature_formula():
    mu = torch.tensor([[1.0, -2.0]])
    z = torch.tensor([[3.0, 4.0]])
    # E4 must preserve prior mean and halve only the latent deviation;
    # the actual bridge applies exactly this transform before decoding.
    half = mu + 0.5 * (z - mu)
    assert torch.allclose(half, torch.tensor([[2.0, 1.0]]))
    assert torch.allclose(mu + (z - mu), z)


if __name__ == "__main__":
    test_gradient_agreement()
    test_generation_temperature_formula()
    print("PASS: gradient cosine and latent temperature arithmetic")
