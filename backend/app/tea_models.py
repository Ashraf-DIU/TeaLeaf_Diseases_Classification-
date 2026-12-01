# Model definitions - identical to the training notebook (auto-generated, do not edit).
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


# --------------------------------------------------------------------------------------
# Pretrained timm backbone + new classification head (ResNet50, DenseNet121, EfficientNet-B0,
# ConvNeXt-Tiny, ViT-B/16, Swin-Tiny)
# --------------------------------------------------------------------------------------
class TimmClassifier(nn.Module):
    def __init__(self, arch, num_classes, pretrained=True, drop=0.3):
        super().__init__()
        self.arch = arch
        self.backbone = timm.create_model(arch, pretrained=pretrained, num_classes=0)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(self.backbone.num_features, num_classes))

    def forward(self, x):
        return self.head(self.backbone(x))

    def backbone_modules(self):
        return [self.backbone]

    def cam_layer(self):
        b = self.backbone
        if self.arch == "resnet50":
            return b.layer4
        if self.arch == "densenet121":
            return b.features
        if self.arch.startswith("efficientnet"):
            return b.bn2
        if self.arch.startswith("convnext"):
            return b.stages
        return None  # transformers: use attention-based explanations instead


# --------------------------------------------------------------------------------------
# Customized CNNs (trained from scratch)
# --------------------------------------------------------------------------------------
class CustomCNN1(nn.Module):
    # Conv(32)-Conv(64)-Conv(128)-Conv(256) + GAP + Dropout + Dense(128) + Dense(C)
    def __init__(self, num_classes, drop=0.4):
        super().__init__()

        def blk(i, o, pool=True):
            layers = [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]
            if pool:
                layers.append(nn.MaxPool2d(2))
            return nn.Sequential(*layers)

        self.features = nn.Sequential(blk(3, 32), blk(32, 64), blk(64, 128), blk(128, 256, pool=False))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(drop),
            nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))

    def cam_layer(self):
        return self.features


class ResBlock(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.c1 = nn.Conv2d(i, o, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(o)
        self.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(o)
        self.short = nn.Identity() if (stride == 1 and i == o) else nn.Sequential(
            nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + self.short(x))


class ResCNN(nn.Module):
    # Initial conv + 4 residual blocks + GAP + Dropout + Dense(C)
    def __init__(self, num_classes, drop=0.4):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.blocks = nn.Sequential(ResBlock(32, 64, 2), ResBlock(64, 128, 2), ResBlock(128, 256, 2), ResBlock(256, 512, 2))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(drop), nn.Linear(512, num_classes))

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))

    def cam_layer(self):
        return self.blocks


# --------------------------------------------------------------------------------------
# Baseline CNN + ViT hybrids (feature concatenation / attention fusion)
# --------------------------------------------------------------------------------------
class CNNViTHybrid(nn.Module):
    def __init__(self, num_classes, fusion="concat", cnn="efficientnet_b0", vit="deit_small_patch16_224",
                 pretrained=True, dim=256, drop=0.3):
        super().__init__()
        self.fusion = fusion
        self.cnn = timm.create_model(cnn, pretrained=pretrained, num_classes=0)
        self.vit = timm.create_model(vit, pretrained=pretrained, num_classes=0)
        cn, vn = self.cnn.num_features, self.vit.num_features
        if fusion == "concat":
            self.head = nn.Sequential(nn.BatchNorm1d(cn + vn), nn.Dropout(drop), nn.Linear(cn + vn, num_classes))
        else:  # attention fusion: self-attention over the two branch tokens
            self.pc, self.pt = nn.Linear(cn, dim), nn.Linear(vn, dim)
            self.attn = nn.MultiheadAttention(dim, 4, batch_first=True)
            self.norm = nn.LayerNorm(dim)
            self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(dim, num_classes))

    def forward(self, x):
        fc, ft = self.cnn(x), self.vit(x)
        if self.fusion == "concat":
            return self.head(torch.cat([fc, ft], 1))
        tok = torch.stack([self.pc(fc), self.pt(ft)], 1)
        a, _ = self.attn(tok, tok, tok)
        tok = self.norm(tok + a)
        return self.head(tok.mean(1))

    def backbone_modules(self):
        return [self.cnn, self.vit]

    def cam_layer(self):
        return self.cnn.bn2


MODEL_REGISTRY = {
    "custom_cnn": lambda nc, pt: CustomCNN1(nc),
    "res_cnn": lambda nc, pt: ResCNN(nc),
    "resnet50": lambda nc, pt: TimmClassifier("resnet50", nc, pt),
    "densenet121": lambda nc, pt: TimmClassifier("densenet121", nc, pt),
    "efficientnet_b0": lambda nc, pt: TimmClassifier("efficientnet_b0", nc, pt),
    "convnext_tiny": lambda nc, pt: TimmClassifier("convnext_tiny", nc, pt),
    "vit_b16": lambda nc, pt: TimmClassifier("vit_base_patch16_224", nc, pt),
    "swin_tiny": lambda nc, pt: TimmClassifier("swin_tiny_patch4_window7_224", nc, pt),
    "cnn_vit_concat": lambda nc, pt: CNNViTHybrid(nc, "concat", pretrained=pt),
    "cnn_vit_attn": lambda nc, pt: CNNViTHybrid(nc, "attn", pretrained=pt),
}


def build_model(name, num_classes, pretrained=True):
    return MODEL_REGISTRY[name](num_classes, pretrained)

# --------------------------------------------------------------------------------------
# Graph construction: every spatial location of the CNN feature map is a node.
# Edge weight  w_ij = exp( -||p_i-p_j||^2 / (2 sigma_p^2)  -  ||f_i-f_j||^2 / (2 sigma_f^2) )
# Each node keeps its k strongest neighbours (self included); the graph is symmetrised.
# Graph nodes/edges always belong to ONE leaf image (no cross-image edges).
# --------------------------------------------------------------------------------------
class GraphBuilder(nn.Module):
    def __init__(self, h=7, w=7, k=8, sigma_p=0.3, sigma_f=1.0):
        super().__init__()
        ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        pos = torch.stack([ys, xs], -1).float().view(-1, 2) / max(h - 1, 1)
        self.register_buffer("d_pos", torch.cdist(pos, pos) ** 2, persistent=False)
        self.k, self.sp, self.sf = k, sigma_p, sigma_f

    @torch.no_grad()
    def forward(self, feats):  # feats: (B, N, D)
        f = F.normalize(feats.float(), dim=-1)
        d_f = torch.cdist(f, f) ** 2
        w = torch.exp(-self.d_pos / (2 * self.sp ** 2) - d_f / (2 * self.sf ** 2))
        k = min(self.k, w.shape[-1])
        idx = w.topk(k, dim=-1).indices
        mask = torch.zeros_like(w, dtype=torch.bool).scatter_(-1, idx, True)
        mask = mask | mask.transpose(1, 2)
        return w, mask


class DenseGCNLayer(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.lin = nn.Linear(i, o)

    def forward(self, h, w, mask):
        A = mask.float() * w
        deg = A.sum(-1).clamp(min=1e-6)
        dinv = deg.pow(-0.5)
        A_hat = dinv.unsqueeze(-1) * A * dinv.unsqueeze(-2)
        return F.elu(self.lin(A_hat @ h))


class DenseSAGELayer(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.ws, self.wn = nn.Linear(i, o), nn.Linear(i, o)

    def forward(self, h, w, mask):
        A = mask.float()
        A = A / A.sum(-1, keepdim=True).clamp(min=1.0)
        return F.elu(self.ws(h) + self.wn(A @ h))


class DenseGATLayer(nn.Module):
    # alpha_ij = softmax_j( LeakyReLU( a^T [W h_i || W h_j] ) + log w_ij )   over the neighbours of i
    def __init__(self, i, o, heads=4, drop=0.1):
        super().__init__()
        self.heads, self.o = heads, o
        self.W = nn.Linear(i, heads * o, bias=False)
        self.a_src = nn.Parameter(torch.empty(1, 1, heads, o))
        self.a_dst = nn.Parameter(torch.empty(1, 1, heads, o))
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)
        self.drop = nn.Dropout(drop)
        self.last_alpha = None

    def forward(self, h, w, mask):
        B, N, _ = h.shape
        z = self.W(h).view(B, N, self.heads, self.o)
        es = (z * self.a_src).sum(-1)  # B,N,H
        ed = (z * self.a_dst).sum(-1)
        e = F.leaky_relu(es.unsqueeze(2) + ed.unsqueeze(1), 0.2)  # B,N(i),N(j),H
        e = e + torch.log(w + 1e-6).unsqueeze(-1)
        e = e.masked_fill(~mask.unsqueeze(-1), -1e9)
        alpha = torch.softmax(e, dim=2)
        self.last_alpha = alpha.detach()
        out = torch.einsum("bijh,bjhd->bihd", self.drop(alpha), z).reshape(B, N, self.heads * self.o)
        return F.elu(out)


class GraphBranch(nn.Module):
    def __init__(self, in_ch, out_dim=256, hid=128, gnn="gat", k=8, layers=2, heads=4, hw=(7, 7),
                 sigma_p=0.3, sigma_f=1.0, drop=0.1):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_ch, hid), nn.LayerNorm(hid), nn.GELU())
        self.builder = GraphBuilder(hw[0], hw[1], k, sigma_p, sigma_f)
        mk = {"gcn": lambda: DenseGCNLayer(hid, hid),
              "sage": lambda: DenseSAGELayer(hid, hid),
              "gat": lambda: DenseGATLayer(hid, hid // heads, heads, drop)}[gnn]
        self.layers = nn.ModuleList([mk() for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hid) for _ in range(layers)])
        self.out = nn.Sequential(nn.Linear(2 * hid, out_dim), nn.LayerNorm(out_dim))
        self.gnn, self.hw = gnn, hw
        self.last_mask = None

    def forward(self, fmap):  # fmap: (B, C, H, W)
        B, C, H, W = fmap.shape
        assert (H, W) == tuple(self.hw), f"graph built for {self.hw}, got {(H, W)}"
        nodes = fmap.flatten(2).transpose(1, 2)
        h = self.proj(nodes)
        with torch.autocast(device_type=fmap.device.type, enabled=False):
            h = h.float()
            w, mask = self.builder(h)
            self.last_mask = mask
            for layer, norm in zip(self.layers, self.norms):
                h = norm(h + layer(h, w, mask))
            g = torch.cat([h.mean(1), h.max(1).values], -1)
            return self.out(g)

    def node_importance(self):
        # attention received by each node in the last GAT layer, averaged over heads -> (B, H, W)
        if self.gnn != "gat" or self.layers[-1].last_alpha is None:
            return None
        a = self.layers[-1].last_alpha.mean(-1)  # B,N,N
        imp = a.sum(1)
        imp = imp / imp.amax(1, keepdim=True).clamp(min=1e-8)
        return imp.view(-1, *self.hw)


# --------------------------------------------------------------------------------------
# RAT-GFN: Region-Aware CNN-Transformer-Graph Feature Fusion Network
#   branches: 'c' = CNN (local lesion/texture), 't' = ViT (global context), 'g' = GNN (region relations)
#   fusion  : 'gated' (learned softmax gate) or 'concat'
# --------------------------------------------------------------------------------------
class RATGFN(nn.Module):
    def __init__(self, num_classes, branches=("c", "t", "g"), fusion="gated", gnn="gat", k=8, pretrained=True,
                 cnn="efficientnet_b0", vit="deit_small_patch16_224", dim=256, drop=0.3, sigma_p=0.3, sigma_f=1.0,
                 graph_hid=128, graph_layers=2, heads=4):
        super().__init__()
        self.branches, self.fusion = tuple(branches), fusion
        self.need_map = ("c" in self.branches) or ("g" in self.branches)
        self.cnn = self.vit = None
        if self.need_map:
            self.cnn = timm.create_model(cnn, pretrained=pretrained, features_only=True, out_indices=(4,))
            ch = self.cnn.feature_info.channels()[-1]
            red = self.cnn.feature_info.reduction()[-1]
            hw = 224 // red
        if "t" in self.branches:
            self.vit = timm.create_model(vit, pretrained=pretrained, num_classes=0)
        self.fmap_tap = nn.Identity()  # hook point for Grad-CAM
        self.proj = nn.ModuleDict()
        if "c" in self.branches:
            self.proj["c"] = nn.Sequential(nn.Linear(ch, dim), nn.LayerNorm(dim))
        if "t" in self.branches:
            self.proj["t"] = nn.Sequential(nn.Linear(self.vit.num_features, dim), nn.LayerNorm(dim))
        if "g" in self.branches:
            self.graph = GraphBranch(ch, dim, graph_hid, gnn, k, graph_layers, heads, (hw, hw), sigma_p, sigma_f)
        nb = len(self.branches)
        if nb > 1 and fusion == "gated":
            self.gate = nn.Sequential(nn.Linear(nb * dim, dim), nn.GELU(), nn.Linear(dim, nb))
        fused = nb * dim if (fusion == "concat" and nb > 1) else dim
        self.head = nn.Sequential(nn.BatchNorm1d(fused), nn.Linear(fused, 256), nn.GELU(), nn.Dropout(drop),
                                  nn.Linear(256, num_classes))
        self.last_beta = None

    def forward(self, x):
        fmap = None
        if self.need_map:
            fmap = self.fmap_tap(self.cnn(x)[-1])
        zs = []
        for b in self.branches:
            if b == "c":
                zs.append(self.proj["c"](fmap.mean((2, 3))))
            elif b == "t":
                zs.append(self.proj["t"](self.vit(x)))
            else:
                zs.append(self.graph(fmap).to(zs[0].dtype if zs else fmap.dtype))
        if len(zs) == 1:
            fused = zs[0]
        elif self.fusion == "gated":
            beta = torch.softmax(self.gate(torch.cat(zs, 1)), dim=1)  # (B, nb)
            self.last_beta = beta.detach()
            fused = sum(beta[:, i:i + 1] * z for i, z in enumerate(zs))
        else:
            fused = torch.cat(zs, 1)
        return self.head(fused)

    def backbone_modules(self):
        return [m for m in (self.cnn, self.vit) if m is not None]

    def cam_layer(self):
        return self.fmap_tap if self.need_map else None


def _reg(name, **kw):
    MODEL_REGISTRY[name] = lambda nc, pt, kw=dict(kw): RATGFN(nc, pretrained=pt, **kw)


_reg("rat_gfn")                                   # proposed: CNN + ViT + GAT, gated fusion (= ablation A7)
_reg("rat_gfn_gcn", gnn="gcn")
_reg("rat_gfn_sage", gnn="sage")
_reg("rat_gfn_k4", k=4)
_reg("rat_gfn_k12", k=12)
_reg("cnn_gcn", branches=("g",), gnn="gcn")       # CNN feature extractor + GNN only
_reg("cnn_sage", branches=("g",), gnn="sage")
_reg("cnn_gat", branches=("g",), gnn="gat")
_reg("A1_cnn", branches=("c",))
_reg("A2_vit", branches=("t",))
_reg("A3_cnn_vit_concat", branches=("c", "t"), fusion="concat")
_reg("A4_cnn_vit_gated", branches=("c", "t"), fusion="gated")
_reg("A5_cnn_gnn_gated", branches=("c", "g"), fusion="gated")
_reg("A6_all_concat", branches=("c", "t", "g"), fusion="concat")
