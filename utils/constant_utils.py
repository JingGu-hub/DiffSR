import torch

PAD, EMPTY = 0, 1
CLIP = 1e12
EPS = 1e-6
DIV_EPS = 1e-4
PREC_DIGITS = 10.0

def pdiv(a: torch.Tensor, b: torch.Tensor, eps: float = DIV_EPS) -> torch.Tensor:
    sgn = torch.where(b >= 0, torch.ones_like(b), -torch.ones_like(b))
    return a / (sgn * b.abs().clamp(min=eps))

BINARY_FUNCS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": pdiv,
    "max": torch.maximum,
    "min": torch.minimum,
    "pow": lambda a, b: torch.sign(a) * torch.exp((b * torch.log(a.abs().clamp(min=1e-6))).clamp(-30, 30))
}

UNARY_FUNCS = {
    "sqrt": lambda a: torch.sqrt(a.abs() + 1e-6),
    "log": lambda a: torch.log(a.abs().clamp(min=1e-6)),
    "abs": torch.abs,
    "neg": torch.neg,
    "inv": lambda a: pdiv(torch.ones_like(a), a),
    "sin": torch.sin,
    "cos": torch.cos,
    "tan": lambda a: torch.tan(a).clamp(-1e4, 1e4),
    "exp": lambda a: torch.exp(a.clamp(max=20.0)),
    "square": lambda a: a * a,
}

