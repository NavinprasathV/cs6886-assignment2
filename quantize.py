"""
quantize.py - our own post-training quantization (PTQ) for MobileNet-v2.

"""
import torch
import torch.nn as nn
import torch.nn.functional as F

MB = 1024 * 1024


# ----------------------------------------------------------------------------
# Bit packing: store `bits` bits per number, so 4-bit weights really use 4 bits
# ----------------------------------------------------------------------------
def pack_bits(codes, bits):
    """Pack integers (each between 0 and 2^bits - 1) into a uint8 tensor."""
    codes = codes.flatten().to(torch.int32)
    if bits == 8:
        return codes.to(torch.uint8)

    # 1) write every number as `bits` separate bits (lowest bit first)
    shifts = torch.arange(bits, device=codes.device)
    bit_matrix = (codes.unsqueeze(1) >> shifts) & 1        # shape [N, bits]
    stream = bit_matrix.flatten()                          # one long 0/1 stream

    # 2) pad with zeros so the length is a multiple of 8
    pad = (-len(stream)) % 8
    zeros = torch.zeros(pad, dtype=stream.dtype, device=stream.device)
    stream = torch.cat([stream, zeros])

    # 3) every group of 8 bits becomes one byte
    byte_weights = 2 ** torch.arange(8, device=stream.device)   # 1,2,4,...,128
    return (stream.view(-1, 8) * byte_weights).sum(1).to(torch.uint8)


def unpack_bits(packed, bits, count):
    """Reverse of pack_bits: return the first `count` integers."""
    packed = packed.to(torch.int32)
    if bits == 8:
        return packed[:count]

    byte_shifts = torch.arange(8, device=packed.device)
    stream = ((packed.unsqueeze(1) >> byte_shifts) & 1).flatten()   # back to 0/1 stream
    stream = stream[: count * bits].view(count, bits)
    number_weights = 2 ** torch.arange(bits, device=packed.device)
    return (stream * number_weights).sum(1)


# ----------------------------------------------------------------------------
# Weight quantization: symmetric, ONE SCALE PER OUTPUT CHANNEL
# ----------------------------------------------------------------------------
def to_fp16_scale(scale):
    """Scales are stored as fp16 (2 bytes). Round them now so what we measure is what we use."""
    return scale.half().float().clamp_min(6.2e-5)

def quantize_weights(W, bits, clip_search=True, fixed_ratio=None):
    """
    W has shape [out_channels, K]. Returns integer codes in [-qmax, qmax]
    and one fp16-rounded scale per output channel.
    fixed_ratio: optional [out_channels, 1] clipping ratios (saved by QAT). If given,
    the scale is max_abs * ratio / qmax and no search is done.
    """
    qmax = 2 ** (bits - 1) - 1                                   # 8 bits -> 127, 4 bits -> 7
    max_abs = W.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)  # largest |weight| per channel

    if fixed_ratio is not None:
        best_scale = to_fp16_scale(max_abs * fixed_ratio / qmax)
    else:
        best_scale = to_fp16_scale(max_abs / qmax)               # plain max-based scale
        if clip_search:
            # Try clipping the range (30%..100% of max); keep the scale with the lowest error per channel.
            best_error = torch.full_like(max_abs, float("inf"))
            for ratio in torch.linspace(0.3, 1.0, 36):
                scale = to_fp16_scale(max_abs * ratio / qmax)
                codes = torch.round(W / scale).clamp(-qmax, qmax)
                error = ((codes * scale - W) ** 2).sum(dim=1, keepdim=True)
                better = error < best_error
                best_error = torch.where(better, error, best_error)
                best_scale = torch.where(better, scale, best_scale)

    codes = torch.round(W / best_scale).clamp(-qmax, qmax).to(torch.int32)
    return codes, best_scale.squeeze(1)


    """
    W has shape [out_channels, K]. Returns integer codes in [-qmax, qmax]
    and one fp16-rounded scale per output channel.
    """
    qmax = 2 ** (bits - 1) - 1                                   # 8 bits -> 127, 4 bits -> 7
    max_abs = W.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)  # largest |weight| per channel
    best_scale = to_fp16_scale(max_abs / qmax)                   # plain max-based scale

    if clip_search:
        # Try clipping the range a bit (30%..100% of max). A smaller range gives
        # finer steps for most weights. Keep the scale with the lowest error per channel.
        best_error = torch.full_like(max_abs, float("inf"))
        for ratio in torch.linspace(0.3, 1.0, 36):
            scale = to_fp16_scale(max_abs * ratio / qmax)
            codes = torch.round(W / scale).clamp(-qmax, qmax)
            error = ((codes * scale - W) ** 2).sum(dim=1, keepdim=True)
            better = error < best_error
            best_error = torch.where(better, error, best_error)
            best_scale = torch.where(better, scale, best_scale)

    codes = torch.round(W / best_scale).clamp(-qmax, qmax).to(torch.int32)
    return codes, best_scale.squeeze(1)

def round_ste(x):
    """round() in the forward pass; in the backward pass the gradient passes straight through (STE)."""
    return x + (torch.round(x) - x).detach()

# ----------------------------------------------------------------------------
# Activation quantization: one scale + zero-point per tensor
# ----------------------------------------------------------------------------


class ActQuant(nn.Module):
    """
    Starts in calibration mode (just watches the values), then freeze() fixes the
    range and from then on forward() rounds activations to `bits` bits.
    """
    def __init__(self, bits, percentile=99.99):
        super().__init__()
        self.bits = bits
        self.percentile = percentile
        self.calibrating = True
        self.low_values = []      # one entry per calibration batch
        self.high_values = []
        self.register_buffer("scale", torch.tensor(1.0))
        self.register_buffer("zero_point", torch.tensor(0.0))

    @torch.no_grad()
    def observe(self, x):
        """Record the (clipped) min and max of this batch. Clipping ignores rare outliers."""
        values = x.detach().flatten().float()
        step = values.numel() // 1_000_000 + 1       # torch.quantile only accepts < 16M numbers,
        values = values[::step]                      # so look at every `step`-th value
        q = torch.tensor([1 - self.percentile / 100, self.percentile / 100], device=values.device)
        low, high = torch.quantile(values, q).tolist()
        self.low_values.append(low)
        self.high_values.append(high)

    @torch.no_grad()
    def freeze(self):
        """Average the calibration batches and compute scale and zero-point."""
        low = sum(self.low_values) / len(self.low_values)
        high = sum(self.high_values) / len(self.high_values)
        low, high = min(low, 0.0), max(high, 0.0)    # the range must contain exact 0
        scale = max(high - low, 1e-8) / (2 ** self.bits - 1)
        self.scale.fill_(scale)
        self.zero_point.fill_(round(-low / scale))
        self.calibrating = False

    def forward(self, x):
        if self.calibrating:
            self.observe(x)
            return x
        q = round_ste(x / self.scale) + self.zero_point
        q = q.clamp(0, 2 ** self.bits - 1)           # integer code
        return (q - self.zero_point) * self.scale    # back to float ("fake quantization")


# ----------------------------------------------------------------------------
# QuantLayer: replaces nn.Conv2d / nn.Linear. Keeps ONLY packed weights in memory.
# ----------------------------------------------------------------------------
class QuantLayer(nn.Module):
    def __init__(self, layer, weight_bits, act_bits, clip_search, act_percentile, fixed_ratio=None):
        super().__init__()
        W = layer.weight.detach().float().cpu()
        self.shape = tuple(W.shape)
        self.count = W.numel()
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        self.qmax = 2 ** (weight_bits - 1) - 1
        self.is_conv = isinstance(layer, nn.Conv2d)
        if self.is_conv:
            self.stride, self.padding = layer.stride, layer.padding
            self.dilation, self.groups = layer.dilation, layer.groups

        # quantize, shift codes to be non-negative (0 .. 2*qmax), then pack into bytes
        codes, scale = quantize_weights(W.reshape(W.shape[0], -1), weight_bits, clip_search, fixed_ratio)
        self.register_buffer("packed", pack_bits(codes + self.qmax, weight_bits))
        self.register_buffer("scale", scale.half())          # per-channel scale (overhead)
        bias = layer.bias.detach().half().cpu() if layer.bias is not None else None
        self.register_buffer("bias", bias)                   # bias kept in fp16

        self.act_quant = ActQuant(act_bits, act_percentile) if act_bits < 32 else nn.Identity()
        self.input_numel = 0                                  # filled during forward (for activation report)

    def get_weight(self):
        """Unpack the integers and multiply by the scales -> float weights for this forward pass."""
        codes = unpack_bits(self.packed, self.weight_bits, self.count).float() - self.qmax
        codes = codes.view(self.shape[0], -1)
        weight = codes * self.scale.float().view(-1, 1)
        return weight.view(self.shape)

    def forward(self, x):
        self.input_numel = x[0].numel()          # size of the input of ONE image
        x = self.act_quant(x)
        weight = self.get_weight()
        bias = None if self.bias is None else self.bias.float()
        if self.is_conv:
            return F.conv2d(x, weight, bias, self.stride, self.padding, self.dilation, self.groups)
        return F.linear(x, weight, bias)


# ----------------------------------------------------------------------------
# Model surgery
# ----------------------------------------------------------------------------
@torch.no_grad()
def fold_bn(model):
    """
    Merge BatchNorm into the Conv2d right before it (model must be in eval mode):
        new_weight = weight * g,   new_bias = (bias - running_mean) * g + beta
        where g = gamma / sqrt(running_var + eps)
    The BN layer is then replaced by nn.Identity(), so its memory disappears.
    """
    for seq in list(model.modules()):
        if not isinstance(seq, nn.Sequential):
            continue
        names = list(seq._modules.keys())
        for i in range(len(names) - 1):
            conv = seq._modules[names[i]]
            bn = seq._modules[names[i + 1]]
            if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
                g = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                conv.weight.mul_(g.view(-1, 1, 1, 1))
                old_bias = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
                conv.bias = nn.Parameter((old_bias - bn.running_mean) * g + bn.bias)
                seq._modules[names[i + 1]] = nn.Identity()
    return model


def replace_module(model, name, new_module):
    """Replace the sub-module called e.g. 'features.3.conv.0.0' by new_module."""
    parent = model
    parts = name.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part)
    parent._modules[parts[-1]] = new_module


def quantize_model(model, weight_bits, act_bits, dw_bits=None, edge_weight_bits=8,
                   edge_act_bits=8, clip_search=True, act_percentile=99.99, ratios=None):
    """
    Replace every Conv2d / Linear by a QuantLayer.
      - first conv and last linear ("edge" layers) use edge_weight_bits / edge_act_bits
      - depthwise convs use dw_bits for weights (if given)
      - all other layers use weight_bits / act_bits
    """
    layers = [(n, m) for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    first_name, last_name = layers[0][0], layers[-1][0]

    for name, layer in layers:
        is_edge = name in (first_name, last_name)
        is_depthwise = isinstance(layer, nn.Conv2d) and layer.groups > 1 and layer.groups == layer.in_channels
        if is_edge:
            w_bits, a_bits = edge_weight_bits, edge_act_bits
        else:
            w_bits = dw_bits if (is_depthwise and dw_bits) else weight_bits
            a_bits = act_bits
        fixed_ratio = None if ratios is None else ratios.get(name)
        replace_module(model, name, QuantLayer(layer, w_bits, a_bits, clip_search, act_percentile, fixed_ratio))
    return model


@torch.no_grad()
def calibrate(model, loader, device):
    """Run calibration images through the model, then freeze all activation quantizers."""
    model.eval()
    for x, _ in loader:
        model(x.to(device))
    for module in model.modules():
        if isinstance(module, ActQuant):
            module.freeze()


# ----------------------------------------------------------------------------
# Memory accounting (real bytes of the tensors held in memory)
# ----------------------------------------------------------------------------
def tensor_bytes(t):
    return t.numel() * t.element_size()


def model_bytes(model):
    """All parameters + buffers held by the model."""
    return sum(tensor_bytes(t) for t in list(model.parameters()) + list(model.buffers()))


def fp32_stats(model):
    """Call BEFORE folding/quantizing: size of the original fp32 model."""
    weight_bytes = sum(tensor_bytes(m.weight) for m in model.modules()
                       if isinstance(m, (nn.Conv2d, nn.Linear)))
    return {"total": model_bytes(model), "weight": weight_bytes}


def size_report(qmodel, fp32):
    packed = scales = biases = act_meta = 0
    for m in qmodel.modules():
        if isinstance(m, QuantLayer):
            packed += tensor_bytes(m.packed)                     # the integer weight codes
            scales += tensor_bytes(m.scale)                      # overhead: per-channel scales
            biases += tensor_bytes(m.bias) if m.bias is not None else 0
            if isinstance(m.act_quant, ActQuant):                # overhead: act scale + zero-point
                act_meta += tensor_bytes(m.act_quant.scale) + tensor_bytes(m.act_quant.zero_point)
    total = model_bytes(qmodel)
    return {
        "fp32_total_mb": fp32["total"] / MB,
        "q_total_mb": total / MB,
        "model_cr": fp32["total"] / total,
        "fp32_weight_mb": fp32["weight"] / MB,
        "packed_weight_mb": packed / MB,
        "weight_cr_incl_scales": fp32["weight"] / (packed + scales),
        "weight_cr_codes_only": fp32["weight"] / packed,
        "scale_kb": scales / 1024,
        "bias_kb": biases / 1024,
        "act_meta_bytes": act_meta,
        "unaccounted_bytes": total - packed - scales - biases - act_meta,   # should be 0
    }


@torch.no_grad()
def activation_report(qmodel, sample, device):
    """
    Activation memory measured for ONE image: we add up the input tensor of every
    conv/linear layer, as fp32 and as quantized (plus 8 bytes of scale + zero-point).
    """
    qmodel.eval()
    qmodel(sample.to(device))
    fp32_bytes = quant_bytes = peak_fp32 = peak_quant = 0
    for m in qmodel.modules():
        if isinstance(m, QuantLayer):
            bits = min(m.act_bits, 32)
            b_fp32 = m.input_numel * 4
            b_quant = -(-m.input_numel * bits // 8)              # ceil(numel * bits / 8)
            if bits < 32:
                b_quant += 8
            fp32_bytes += b_fp32
            quant_bytes += b_quant
            peak_fp32 = max(peak_fp32, b_fp32)
            peak_quant = max(peak_quant, b_quant)
    return {"act_fp32_kb": fp32_bytes / 1024, "act_q_kb": quant_bytes / 1024,
            "act_cr": fp32_bytes / quant_bytes, "act_peak_cr": peak_fp32 / peak_quant}


if __name__ == "__main__":
    # Self-test: packing and unpacking must give back exactly the same numbers
    for bits in range(2, 9):
        numbers = torch.randint(0, 2 ** bits, (1001,))
        restored = unpack_bits(pack_bits(numbers, bits), bits, 1001).to(numbers.dtype)
        assert torch.equal(restored, numbers), f"packing failed for {bits} bits"
    print("pack/unpack OK for 2..8 bits")