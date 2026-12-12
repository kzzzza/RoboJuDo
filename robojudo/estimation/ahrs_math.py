"""Float32 AHRS equations from the supplied UFO heading-residual contract."""

import torch
from torch.nn import functional as F


def normalize(q):
    return F.normalize(q, dim=-1, eps=1e-8)


def multiply(q, r):
    w, v = q[..., :1], q[..., 1:]
    x, u = r[..., :1], r[..., 1:]
    return torch.cat((w * x - (v * u).sum(-1, keepdim=True), w * u + x * v + torch.cross(v, u, dim=-1)), -1)


def rotate(q, v):
    t = 2 * torch.cross(q[..., 1:], v, dim=-1)
    return v + q[..., :1] * t + torch.cross(q[..., 1:], t, dim=-1)


def inverse_rotate(q, v):
    return rotate(torch.cat((q[..., :1], -q[..., 1:]), -1), v)


def exponential(rotvec):
    angle = torch.linalg.vector_norm(rotvec, dim=-1, keepdim=True)
    return torch.cat((torch.cos(angle / 2), 0.5 * torch.sinc(angle / (2 * torch.pi)) * rotvec), -1)


def stationary_initialization(specific_force):
    u = F.normalize(specific_force, dim=-1)
    roll = torch.atan2(u[:, 1], u[:, 2])
    pitch = torch.atan2(-u[:, 0], torch.sqrt(u[:, 1:].square().sum(-1)).clamp_min(1e-6))
    zero = torch.zeros_like(roll)
    qr = torch.stack((torch.cos(roll / 2), torch.sin(roll / 2), zero, zero), -1)
    qp = torch.stack((torch.cos(pitch / 2), zero, torch.sin(pitch / 2), zero), -1)
    return normalize(multiply(qp, qr))


def ahrs(qhat, gyro, specific_force, dt=0.005):
    up = torch.zeros_like(gyro)
    up[:, 2] = 1
    measured = F.normalize(specific_force, dim=-1)
    expected = inverse_rotate(qhat, up)
    norm = specific_force.norm(dim=-1, keepdim=True)
    weight = (1 - (norm - 9.81).abs() / 0.75).clamp(0, 1)
    correction = 0.8 * weight * torch.cross(measured, expected, dim=-1)
    return normalize(multiply(qhat, exponential((gyro + correction) * dt)))


def matrix(q):
    """Body-to-startup matrix, wxyz; no simulator quaternion is accepted."""
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).reshape(-1, 3, 3)
