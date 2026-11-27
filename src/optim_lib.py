"""Optimizer families used by all controllers: sgd, adamw, lion, muon.

All are built through `build_optimizer(family, named_params, lr, wd)` so that the static
baselines and the agentic controller use the *same* implementations.
"""
import torch


class Lion(torch.optim.Optimizer):
    """Lion (Chen et al. 2023): sign(β1·m + (1-β1)·g) update, decoupled weight decay."""

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "exp_avg" not in st:
                    st["exp_avg"] = torch.zeros_like(p)
                m = st["exp_avg"]
                if g["weight_decay"]:
                    p.mul_(1 - g["lr"] * g["weight_decay"])
                upd = (m * b1 + p.grad * (1 - b1)).sign_()
                p.add_(upd, alpha=-g["lr"])
                m.mul_(b2).add_(p.grad, alpha=1 - b2)


def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    X = X / (X.norm() + eps)
    tr = G.size(0) > G.size(1)
    if tr:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if tr:
        X = X.T
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """Muon with Nesterov momentum and Moonlight RMS-matching scale 0.2*sqrt(max(m,n)),
    so its LR lives on the same scale as AdamW. Use only for >=2D hidden weights."""

    def __init__(self, params, lr=1e-3, momentum=0.95, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p)
                buf = st["buf"]
                buf.mul_(g["momentum"]).add_(p.grad)
                gg = p.grad.add(buf, alpha=g["momentum"])
                mat = gg.reshape(len(gg), -1)
                upd = zeropower_via_newtonschulz5(mat).view_as(p)
                scale = 0.2 * max(mat.shape) ** 0.5
                if g["weight_decay"]:
                    p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(upd, alpha=-g["lr"] * scale)


class MultiOpt:
    """Wraps several optimizers so they act as one (used for Muon + aux AdamW)."""

    def __init__(self, opts):
        self.opts = opts

    @property
    def param_groups(self):
        return [g for o in self.opts for g in o.param_groups]

    def step(self):
        for o in self.opts:
            o.step()

    def zero_grad(self, set_to_none=True):
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)


FAMILIES = ["sgd", "adamw", "lion", "muon"]


def is_normbias(name, p):
    """Agent v7 'normbias' group: every parameter with < 2 dims (BatchNorm affine weights/biases and all biases).
    The 'main' group holds the conv / linear weights (>= 2 dims)."""
    return p.ndim < 2


def build_optimizer(family, named_params, lr, wd, muon_filter=None, split_normbias=False):
    """Return an optimizer-like object whose param_groups all have key 'base_lr' (=lr)
    so a controller can rescale by schedule factors.

    muon_filter(name, p) -> bool decides which params Muon handles (others -> aux AdamW).
    split_normbias (agent v7, AdamW only): two param groups, 'main' (>= 2-dim weights) and 'normbias' (< 2-dim
    params), with the same lr / wd at construction; set_group_hparams() then sets per-group multipliers in place.
    Default False = the single-group behaviour used by every static baseline and every pre-v7 control.
    """
    named_params = [(n, p) for n, p in named_params if p.requires_grad]
    params = [p for _, p in named_params]
    if split_normbias:
        assert family == "adamw", "the v7 per-group split is defined for AdamW only"
        main = [p for n, p in named_params if not is_normbias(n, p)]
        nb = [p for n, p in named_params if is_normbias(n, p)]
        opt = torch.optim.AdamW([dict(params=main, group="main"), dict(params=nb, group="normbias")], lr=lr,
                                betas=(0.9, 0.99), weight_decay=wd, eps=1e-8)
    elif family == "sgd":
        opt = torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True, weight_decay=wd)
    elif family == "adamw":
        opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.99), weight_decay=wd, eps=1e-8)
    elif family == "lion":
        opt = Lion(params, lr=lr, betas=(0.9, 0.99), weight_decay=wd)
    elif family == "muon":
        if muon_filter is None:
            muon_filter = lambda n, p: p.ndim >= 2  # noqa: E731
        mp = [p for n, p in named_params if muon_filter(n, p)]
        ap = [p for n, p in named_params if not muon_filter(n, p)]
        opts = [Muon(mp, lr=lr, momentum=0.95, weight_decay=wd)]
        if ap:
            opts.append(torch.optim.AdamW(ap, lr=lr, betas=(0.9, 0.99), weight_decay=wd))
        opt = MultiOpt(opts)
    else:
        raise ValueError(family)
    for g in opt.param_groups:
        g["base_lr"] = lr
        g["base_wd"] = g["weight_decay"]  # family weight decay; agent v5 scales it in place (set_wd_mult)
    return opt


def set_lr(opt, factor):
    for g in opt.param_groups:
        g["lr"] = g["base_lr"] * factor
        if "lr_scale" in g:  # agent v7 per-group LR multiplier (absent for every pre-v7 optimizer -> unchanged)
            g["lr"] = g["lr"] * g["lr_scale"]


def set_wd_mult(opt, mult):
    """Agent v5: scale every param group's weight decay to base_wd * mult, in place. Optimizer state (moments,
    step counters) is untouched and no optimizer step is taken. (The LR multiplier needs no separate setter: it
    enters the per-step factor passed to set_lr.)"""
    for g in opt.param_groups:
        g["weight_decay"] = g["base_wd"] * float(mult)


def set_group_hparams(opt, wd_mult=1.0, nb_wd_mult=1.0, nb_lr_mult=1.0):
    """Agent v7: in place, per param group. Every group: weight_decay = base_wd * wd_mult; the 'normbias' group
    additionally gets weight_decay *= nb_wd_mult and an LR scale nb_lr_mult (applied by set_lr on every step).
    nb_* are relative to the main group's value. No optimizer-state reset, no optimizer step."""
    for g in opt.param_groups:
        g["weight_decay"] = g["base_wd"] * float(wd_mult)
        if g.get("group") == "normbias":
            g["weight_decay"] = g["weight_decay"] * float(nb_wd_mult)
            g["lr_scale"] = float(nb_lr_mult)


def group_hparams(opt, factor=1.0):
    """Absolute (lr, weight_decay) per named group at schedule factor `factor` (agent-v7 logging)."""
    out = {}
    for g in opt.param_groups:
        out[g.get("group", "all")] = dict(lr=g["base_lr"] * factor * g.get("lr_scale", 1.0),
                                          weight_decay=g["weight_decay"])
    return out


def get_wd(opt):
    return [g["weight_decay"] for g in opt.param_groups]


# ---------------------------------------------------------------------------------------------
# Agent v2: optimizer-state carry-over on a family switch.
# ---------------------------------------------------------------------------------------------
REWARM_V2 = 5  # re-warmup steps after a switch / rollback (v1 used 20 on CIFAR, 10 on GSM8K)


def _base_opts(opt):
    return list(opt.opts) if isinstance(opt, MultiOpt) else [opt]


def _momentum_ema(o, st):
    """Estimate of the EMA-of-gradient (first moment) held by optimizer `o` for one parameter, or None."""
    if isinstance(o, torch.optim.AdamW):
        if "exp_avg" not in st:
            return None
        t = float(st["step"])
        b1 = o.defaults["betas"][0]
        return st["exp_avg"] / (1 - b1 ** t) if t > 0 else None
    if isinstance(o, Lion):
        return st.get("exp_avg")
    if isinstance(o, Muon):  # buf = m*buf + g  -> steady state g/(1-m)
        return st["buf"] * (1 - o.defaults["momentum"]) if "buf" in st else None
    if isinstance(o, torch.optim.SGD):
        b = st.get("momentum_buffer")
        return b * (1 - o.defaults["momentum"]) if b is not None else None
    return None


@torch.no_grad()
def transfer_state(old_opt, new_opt):
    """Carry optimizer state across a family switch, where it is meaningful.

    - AdamW-managed params whose old optimizer was also AdamW (e.g. Muon's auxiliary AdamW group <-> full
      AdamW): copy exp_avg, exp_avg_sq and step exactly.
    - Momentum-style targets (Muon buf, SGD momentum_buffer, Lion exp_avg): initialise from the old first
      moment (any family), rescaled between EMA form and sum form, when shapes match.
    - AdamW targets without an old second moment start fresh (a first moment without exp_avg_sq would
      make the first AdamW updates explode).
    Returns a dict with counts of carried tensors.
    """
    if old_opt is None:
        return dict(adam_moments=0, momentum=0)
    old = {}
    for o in _base_opts(old_opt):
        for p, st in o.state.items():
            if st:
                old[p] = (o, st)
    n_adam = n_mom = 0
    for o in _base_opts(new_opt):
        for g in o.param_groups:
            for p in g["params"]:
                if p not in old:
                    continue
                oo, st = old[p]
                if isinstance(o, torch.optim.AdamW):
                    if isinstance(oo, torch.optim.AdamW) and "exp_avg_sq" in st:
                        o.state[p] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}
                        n_adam += 1
                    continue
                ema = _momentum_ema(oo, st)
                if ema is None or ema.shape != p.shape:
                    continue
                if isinstance(o, Muon):
                    o.state[p] = {"buf": (ema / (1 - o.defaults["momentum"])).clone()}
                elif isinstance(o, torch.optim.SGD):
                    o.state[p] = {"momentum_buffer": (ema / (1 - o.defaults["momentum"])).clone()}
                elif isinstance(o, Lion):
                    o.state[p] = {"exp_avg": ema.clone()}
                else:
                    continue
                n_mom += 1
    return dict(adam_moments=n_adam, momentum=n_mom)
