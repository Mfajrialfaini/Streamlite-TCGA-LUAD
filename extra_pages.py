"""Halaman tambahan Dashboard Streamlit TCGA-LUAD EGFR:
1. Analisis Slide Gagal Uji (Swin-T + ABMIL, Swin-T + CLAM-SB, DenseNet201 + ABMIL)
2. Prediksi Mutasi EGFR dengan 3 Opsi Backbone/Agregator (Swin-T + ABMIL, Swin-T + CLAM-SB, DenseNet201 + ABMIL)
"""
from __future__ import annotations

import io
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

BASE = Path(__file__).parent
DATA = BASE / "data"
ASSETS = BASE / "assets"

NAVY, LIGHT, ORANGE, GREEN, RED = "#3B82F6", "#A78BFA", "#F59E0B", "#22C55E", "#EF4444"

MODEL_SPECS = {
    "Swin-T + ABMIL": {
        "agg": "ABMIL",
        "backbone": "Swin",
        "backbone_label": "Swin Transformer Tiny (768-d)",
        "feat_dim": 768,
        "rep_seed": 44,
        "ckpt_prefix": "ABMIL_Swin",
        "color": NAVY,
    },
    "Swin-T + CLAM-SB": {
        "agg": "CLAM",
        "backbone": "Swin",
        "backbone_label": "Swin Transformer Tiny (768-d)",
        "feat_dim": 768,
        "rep_seed": 42,
        "ckpt_prefix": "CLAM_Swin",
        "color": LIGHT,
    },
    "DenseNet201 + ABMIL": {
        "agg": "ABMIL",
        "backbone": "Dense",
        "backbone_label": "DenseNet201 CNN (1920-d)",
        "feat_dim": 1920,
        "rep_seed": 42,
        "ckpt_prefix": "ABMIL_Dense",
        "color": ORANGE,
    },
}


def _note(text: str):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def _find_ckpt_dir() -> Path | None:
    candidates = [
        BASE / "checkpoints",
        BASE / "Hasil_Skenario_v3" / "checkpoints",
        BASE.parent / "Hasil_Skenario_v3" / "checkpoints",
    ]
    for p in candidates:
        if p.exists() and any(p.glob("*.pt")):
            return p
    return None


@st.cache_data(show_spinner=False)
def load_test_predictions() -> pd.DataFrame | None:
    p = DATA / "test_predictions_v3.csv"
    if p.exists():
        return pd.read_csv(p)
    return None


# ==============================================================================
# HALAMAN 1: ANALISIS SLIDE GAGAL UJI
# ==============================================================================
def _eval_subset(df: pd.DataFrame, mode: str, threshold: float) -> dict[str, pd.DataFrame]:
    """Kembalikan DataFrame 40 WSI per model sesuai mode seed & ambang keputusan."""
    out: dict[str, pd.DataFrame] = {}
    for mname, spec in MODEL_SPECS.items():
        dm = df[df["Model"] == mname].copy()
        if mode == "Seed Representatif (Utama)":
            sub = dm[dm["Seed"] == spec["rep_seed"]].copy()
        elif mode in ("Seed 42", "Seed 43", "Seed 44"):
            s = int(mode.split()[-1])
            sub = dm[dm["Seed"] == s].copy()
        else:
            # Rerata / konsensus 3 seed
            dm["_fail"] = ((dm["P_Mutant"] >= threshold) != (dm["Label_Asli"] == "Mutant")).astype(int)
            sub = (
                dm.groupby(["Patient_ID", "WSI_ID", "Label_Asli", "Jumlah_Patch"], as_index=False)
                .agg(P_Mutant=("P_Mutant", "mean"), Gagal_Count=("_fail", "sum"))
            )

        y_true = sub["Label_Asli"] == "Mutant"
        if mode == "Selalu Gagal di 3/3 Seed":
            y_pred_fail = sub["Gagal_Count"] == 3
            hasil = []
            for yt, fl in zip(y_true, y_pred_fail):
                if yt and fl:
                    hasil.append("FN")
                elif yt and not fl:
                    hasil.append("TP")
                elif (not yt) and fl:
                    hasil.append("FP")
                else:
                    hasil.append("TN")
            sub["Hasil_Eval"] = hasil
            sub["Gagal_Eval"] = y_pred_fail
        else:
            y_pred = sub["P_Mutant"] >= threshold
            hasil = []
            for yt, yp in zip(y_true, y_pred):
                if yt and yp:
                    hasil.append("TP")
                elif yt and not yp:
                    hasil.append("FN")
                elif (not yt) and (not yp):
                    hasil.append("TN")
                else:
                    hasil.append("FP")
            sub["Hasil_Eval"] = hasil
            sub["Gagal_Eval"] = sub["Hasil_Eval"].isin(["FN", "FP"])

        out[mname] = sub.sort_values(["Hasil_Eval", "Patient_ID"]).reset_index(drop=True)
    return out


def _render_name_pills(names: list[str], border_color: str, bg_rgba: str) -> str:
    if not names:
        return '<div style="opacity:.65;font-size:.88rem;padding:.3rem 0"><i>Tidak ada slide gagal</i></div>'
    pills = "".join(
        f'<span style="display:inline-block;background:{bg_rgba};border:1px solid {border_color};'
        f'border-radius:8px;padding:.24rem .62rem;margin:.2rem .28rem .2rem 0;'
        f'font-family:Consolas,monospace;font-size:.84rem;font-weight:600;word-break:break-all">{n}</span>'
        for n in names
    )
    return f'<div style="margin:.25rem 0 .65rem 0">{pills}</div>'


def page_failed_slides():
    st.title("❌ Analisis Slide Gagal Prediksi (Data Uji)")
    st.caption(
        "Perbandingan jumlah dan daftar nama slide yang salah diprediksi pada 40 WSI uji independen "
        "(10 EGFR Mutant · 30 EGFR Wildtype) untuk ketiga kombinasi model."
    )

    df = load_test_predictions()
    if df is None:
        st.error("File `data/test_predictions_v3.csv` belum ditemukan.")
        return

    with st.container(border=True):
        c1, c2, c3 = st.columns([1.4, 1.3, 1.1])
        mode = c1.selectbox(
            "Basis evaluasi matriks uji",
            [
                "Seed Representatif (Utama)",
                "Selalu Gagal di 3/3 Seed",
                "Rerata Probabilitas 3 Seed",
                "Seed 42",
                "Seed 43",
                "Seed 44",
            ],
            index=0,
            help="Seed representatif mengikuti pemilihan validasi CV di Bab IV: Swin-T+ABMIL (seed 44), Swin-T+CLAM-SB (seed 42), DenseNet201+ABMIL (seed 42).",
        )
        name_fmt = c2.radio(
            "Tampilan nama slide",
            ["Nama Singkat (Patient ID)", "Nama Lengkap Slide (.svs / WSI ID)"],
            index=0,
            horizontal=False,
        )
        threshold = c3.slider(
            "Ambang klasifikasi",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
        )

    eval_map = _eval_subset(df, mode, threshold)
    col_name = "Patient_ID" if "Singkat" in name_fmt else "WSI_ID"

    # 1. Kartu ringkasan jumlah slide gagal
    st.subheader("Jumlah slide gagal per model (dari 40 WSI uji)")
    cols = st.columns(3)
    summary_rows = []
    for col, (mname, spec) in zip(cols, MODEL_SPECS.items()):
        sub = eval_map[mname]
        n_fn = int((sub["Hasil_Eval"] == "FN").sum())
        n_fp = int((sub["Hasil_Eval"] == "FP").sum())
        n_tp = int((sub["Hasil_Eval"] == "TP").sum())
        n_tn = int((sub["Hasil_Eval"] == "TN").sum())
        n_fail = n_fn + n_fp
        acc = (40 - n_fail) / 40.0 * 100.0
        seed_lbl = f"seed {spec['rep_seed']}" if mode == "Seed Representatif (Utama)" else mode.lower()
        col.metric(
            f"{mname} ({seed_lbl})",
            f"{n_fail} / 40 gagal",
            f"{n_fn} FN (Mutan terlewat) · {n_fp} FP (Wildtype salah) · Akurasi {acc:.1f}%",
            delta_color="off",
        )
        summary_rows.append({
            "Model": mname,
            "Total Gagal": n_fail,
            "FN (Mutant → Wildtype)": n_fn,
            "FP (Wildtype → Mutant)": n_fp,
            "TP": n_tp,
            "TN": n_tn,
            "Benar": 40 - n_fail,
        })

    sum_df = pd.DataFrame(summary_rows)

    # 2. Grafik perbandingan jumlah gagal & matriks uji
    g1, g2 = st.columns([1.15, 1])
    with g1:
        fig = go.Figure()
        fig.add_bar(
            name="FN · Mutant salah jadi Wildtype",
            x=sum_df["Model"],
            y=sum_df["FN (Mutant → Wildtype)"],
            marker_color=RED,
            text=sum_df["FN (Mutant → Wildtype)"],
            textposition="outside",
        )
        fig.add_bar(
            name="FP · Wildtype salah jadi Mutant",
            x=sum_df["Model"],
            y=sum_df["FP (Wildtype → Mutant)"],
            marker_color=ORANGE,
            text=sum_df["FP (Wildtype → Mutant)"],
            textposition="outside",
        )
        fig.add_bar(
            name="Total Slide Gagal",
            x=sum_df["Model"],
            y=sum_df["Total Gagal"],
            marker_color=NAVY,
            text=sum_df["Total Gagal"],
            textposition="outside",
        )
        ymax = max(int(sum_df["Total Gagal"].max()) + 4, 10)
        fig.update_layout(
            barmode="group",
            height=330,
            title="Perbandingan Jumlah Slide Gagal pada Matriks Uji",
            yaxis=dict(title="Jumlah WSI", range=[0, ymax]),
            margin=dict(l=10, r=10, t=45, b=10),
            legend=dict(orientation="h", y=1.13, x=0),
        )
        st.plotly_chart(fig, width="stretch")

    with g2:
        st.markdown("**Ringkasan Matriks Uji (Confusion Matrix, N = 40 WSI)**")
        st.dataframe(sum_df, hide_index=True, width="stretch")
        _note(
            "<b>FN (False Negative)</b> = slide asli <i>EGFR Mutant</i> tetapi diprediksi <i>Wildtype</i> · "
            "<b>FP (False Positive)</b> = slide asli <i>EGFR Wildtype</i> tetapi diprediksi <i>Mutant</i>."
        )

    # 3. Daftar nama slide yang gagal diprediksi per model (FOKUS NAMA SLIDE SAJA)
    st.subheader("Daftar nama slide yang salah diprediksi per model")
    mcols = st.columns(3)
    failed_sets: dict[str, set[str]] = {}
    for col, (mname, spec) in zip(mcols, MODEL_SPECS.items()):
        sub = eval_map[mname]
        fn_names = sub.loc[sub["Hasil_Eval"] == "FN", col_name].tolist()
        fp_names = sub.loc[sub["Hasil_Eval"] == "FP", col_name].tolist()
        all_fail_names = sub.loc[sub["Gagal_Eval"], col_name].tolist()
        failed_sets[mname] = set(all_fail_names)

        with col:
            with st.container(border=True):
                st.markdown(
                    f'<div style="border-left:4px solid {spec["color"]};padding-left:.6rem;margin-bottom:.6rem">'
                    f'<div style="font-weight:800;font-size:1.05rem">{mname}</div>'
                    f'<div style="font-size:.82rem;opacity:.8">{spec["backbone_label"]} · Total salah: <b>{len(all_fail_names)} slide</b></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(f"**🔴 False Negative — Mutant terlewat ({len(fn_names)})**")
                st.markdown(
                    _render_name_pills(fn_names, "rgba(239,68,68,.65)", "rgba(239,68,68,.16)"),
                    unsafe_allow_html=True,
                )
                st.markdown(f"**🟠 False Positive — Wildtype salah ({len(fp_names)})**")
                st.markdown(
                    _render_name_pills(fp_names, "rgba(245,158,11,.65)", "rgba(245,158,11,.16)"),
                    unsafe_allow_html=True,
                )

    # 4. Irisan kegagalan lintas model
    st.subheader("Irisan nama slide gagal lintas model")
    s_abmil = failed_sets["Swin-T + ABMIL"]
    s_clam = failed_sets["Swin-T + CLAM-SB"]
    s_dense = failed_sets["DenseNet201 + ABMIL"]

    common_all = sorted(s_abmil & s_clam & s_dense)
    common_swin = sorted((s_abmil & s_clam) - s_dense)
    rescued_by_swin = sorted(s_dense - s_abmil)

    ic1, ic2, ic3 = st.columns(3)
    with ic1:
        with st.container(border=True):
            st.markdown(f"**⚠️ Gagal di Ketiga Model Sekaligus ({len(common_all)})**")
            st.markdown(
                _render_name_pills(common_all, "rgba(239,68,68,.7)", "rgba(239,68,68,.18)"),
                unsafe_allow_html=True,
            )
    with ic2:
        with st.container(border=True):
            st.markdown(f"**🟣 Gagal Khusus Kedua Model Swin-T ({len(common_swin)})**")
            st.markdown(
                _render_name_pills(common_swin, "rgba(167,139,250,.7)", "rgba(167,139,250,.18)"),
                unsafe_allow_html=True,
            )
    with ic3:
        with st.container(border=True):
            st.markdown(f"**✅ Gagal di DenseNet201 tetapi Benar di Swin-T+ABMIL ({len(rescued_by_swin)})**")
            st.markdown(
                _render_name_pills(rescued_by_swin, "rgba(34,197,94,.7)", "rgba(34,197,94,.16)"),
                unsafe_allow_html=True,
            )

    with st.expander("📋 Tabel daftar nama slide gagal per model (format salin-tempel)"):
        max_len = max((len(v) for v in failed_sets.values()), default=0)
        table_dict = {}
        for mname in MODEL_SPECS:
            sub = eval_map[mname]
            items = [
                f"{r[col_name]} ({r['Hasil_Eval']})"
                for _, r in sub[sub["Gagal_Eval"]].iterrows()
            ]
            table_dict[mname] = items + [""] * (max_len - len(items))
        st.dataframe(pd.DataFrame(table_dict), hide_index=True, width="stretch")


# ==============================================================================
# UTILITAS MACENKO & PYTORCH INFERENCE (LAZY LOADED)
# ==============================================================================
def _to_od(pix: np.ndarray, io_val: float = 255.0) -> np.ndarray:
    i_norm = np.clip(pix.astype(np.float64), 1.0, 255.0) / io_val
    return -np.log10(i_norm)


def _od_to_rgb(od: np.ndarray, io_val: float = 255.0) -> np.ndarray:
    return io_val * np.power(10.0, -od)


def _fit_from_od(od: np.ndarray, alpha: float = 1.0, beta: float = 0.15):
    tissue = ~np.any(od < beta, axis=1)
    od_hat = od[tissue]
    if od_hat.shape[0] < 100:
        raise ValueError("Piksel jaringan terlalu sedikit untuk estimasi Macenko.")
    _, _, vt = np.linalg.svd(od_hat, full_matrices=False)
    plane = vt[:2].T.copy()
    if plane[:, 0].sum() < 0:
        plane[:, 0] = -plane[:, 0]
    proj = od_hat @ plane
    proj = proj / np.maximum(np.linalg.norm(proj, axis=1, keepdims=True), 1e-12)
    phi = np.arctan2(proj[:, 1], proj[:, 0])
    lo, hi = np.percentile(phi, [alpha, 100 - alpha])
    v1 = plane @ np.array([np.cos(lo), np.sin(lo)])
    v2 = plane @ np.array([np.cos(hi), np.sin(hi)])
    he = np.stack([v1, v2], axis=1) if v1[0] > v2[0] else np.stack([v2, v1], axis=1)
    c = np.linalg.pinv(he) @ od.T
    majority = np.argmax(c, axis=0)
    max_c = np.empty(2)
    for k in range(2):
        vals = c[k, tissue & (majority == k)]
        if vals.size < 20:
            vals = c[k, tissue]
        max_c[k] = np.percentile(vals, 99)
    return he, max_c


@st.cache_data(show_spinner=False)
def _get_macenko_reference():
    ref_path = ASSETS / "macenko_samples" / "reference.png"
    if not ref_path.exists():
        return None
    rgb = np.array(Image.open(ref_path).convert("RGB"))
    he_ref, maxc_ref = _fit_from_od(_to_od(rgb.reshape(-1, 3)))
    return he_ref, maxc_ref


def apply_macenko_safe(rgb: np.ndarray) -> tuple[np.ndarray, bool]:
    """Normalisasi warna Macenko sesuai macenko_luad.py; fallback ke RGB asli jika piksel stain minim."""
    ref = _get_macenko_reference()
    if ref is None:
        return rgb, False
    he_ref, maxc_ref = ref
    try:
        h, w, _ = rgb.shape
        od = _to_od(rgb.reshape(-1, 3))
        he, maxc = _fit_from_od(od)
        c = np.linalg.pinv(he) @ od.T
        scale = maxc / maxc_ref
        if not np.all(np.isfinite(scale)) or np.any(scale < 1e-6):
            return rgb, False
        out = _od_to_rgb(he_ref @ (c / scale[:, None]))
        norm_rgb = np.clip(np.rint(out), 0, 255).T.reshape(h, w, 3).astype(np.uint8)
        return norm_rgb, True
    except Exception:
        return rgb, False


def extract_patches_from_pil(img: Image.Image, tile_large: bool = True, max_patches: int = 256) -> list[tuple[str, np.ndarray]]:
    """Ubah gambar menjadi daftar patch RGB 224×224.
    Jika gambar berukuran besar (> 320×320) dan tile_large=True, potong grid 224×224 non-overlapping dengan filter jaringan.
    """
    rgb = np.array(img.convert("RGB"))
    h, w, _ = rgb.shape
    if not tile_large or (h <= 320 and w <= 320):
        if (h, w) != (224, 224):
            rgb = np.array(img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR))
        return [("patch_0", rgb)]

    patches = []
    scored = []
    for y in range(0, h - 224 + 1, 224):
        for x in range(0, w - 224 + 1, 224):
            tile = rgb[y : y + 224, x : x + 224]
            # Deteksi jaringan sederhana: piksel tidak terlalu putih (gray < 225) dan punya variasi warna
            gray = tile.mean(axis=2)
            tissue_frac = float((gray < 225).mean())
            if tissue_frac >= 0.35:
                scored.append((tissue_frac, f"tile_y{y}_x{x}", tile))
    if not scored:
        resized = np.array(img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR))
        return [("resized_full", resized)]
    scored.sort(key=lambda t: t[0], reverse=True)
    for _, name, tile in scored[:max_patches]:
        patches.append((name, tile))
    return patches


@st.cache_resource(show_spinner=False)
def load_backbone(backbone_key: str):
    """Muat encoder beku Swin-T (768-d) atau DenseNet201 (1920-d)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    import torch.nn as nn

    if backbone_key == "Swin":
        import timm
        try:
            model = timm.create_model("swin_tiny_patch4_window7_224.ms_in1k", pretrained=True, num_classes=0)
        except Exception:
            os.environ.pop("HF_HUB_OFFLINE", None)
            model = timm.create_model("swin_tiny_patch4_window7_224", pretrained=True, num_classes=0)
    else:
        from torchvision import models
        model = models.densenet201(weights=models.DenseNet201_Weights.IMAGENET1K_V1)
        model.classifier = nn.Identity()

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@st.cache_resource(show_spinner=False)
def load_mil_checkpoint(agg: str, feat_dim: int, ckpt_path_str: str):
    """Muat bobot ABMIL atau CLAM_SB dari file .pt sesuai Source Code 4.5."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class GatedAttention(nn.Module):
        def __init__(self, L=512, D=128, dropout=0.25):
            super().__init__()
            self.a = nn.Sequential(nn.Linear(L, D), nn.Tanh(), nn.Dropout(dropout))
            self.b = nn.Sequential(nn.Linear(L, D), nn.Sigmoid(), nn.Dropout(dropout))
            self.c = nn.Linear(D, 1)

        def forward(self, x):
            return self.c(self.a(x) * self.b(x))

    class ABMIL(nn.Module):
        def __init__(self, in_dim, hid=512, att=128, dropout=0.25):
            super().__init__()
            self.fc = nn.Sequential(nn.Linear(in_dim, hid), nn.ReLU(), nn.Dropout(dropout))
            self.att = GatedAttention(hid, att, dropout)
            self.cls = nn.Linear(hid, 1)

        def forward(self, h):
            h = self.fc(h)
            a = F.softmax(self.att(h).t(), dim=1)
            z = a @ h
            return self.cls(z).view(-1), a.view(-1)

    class CLAM_SB(nn.Module):
        def __init__(self, in_dim, hid=512, att=128, dropout=0.25, k_sample=8):
            super().__init__()
            self.fc = nn.Sequential(nn.Linear(in_dim, hid), nn.ReLU(), nn.Dropout(dropout))
            self.att = GatedAttention(hid, att, dropout)
            self.bag_cls = nn.Linear(hid, 1)
            self.inst_cls = nn.ModuleList([nn.Linear(hid, 2) for _ in range(2)])
            self.k = k_sample

        def forward(self, h):
            h = self.fc(h)
            a = F.softmax(self.att(h).t(), dim=1)
            z = a @ h
            return self.bag_cls(z).view(-1), a.view(-1)

    model = ABMIL(feat_dim) if agg == "ABMIL" else CLAM_SB(feat_dim)
    sd = torch.load(ckpt_path_str, map_location="cpu")
    model.load_state_dict(sd, strict=(agg == "ABMIL"))
    model.eval()
    return model


def extract_features_batch(patches_rgb: list[np.ndarray], backbone_key: str, batch_size: int = 32) -> np.ndarray:
    import torch

    backbone = load_backbone(backbone_key)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    feats = []
    with torch.no_grad():
        for i in range(0, len(patches_rgb), batch_size):
            batch = np.stack(patches_rgb[i : i + batch_size], axis=0).astype(np.float32) / 255.0
            batch = np.transpose(batch, (0, 3, 1, 2))
            batch = (batch - mean) / std
            x = torch.from_numpy(batch)
            f = backbone(x).cpu().numpy()
            feats.append(f)
    return np.concatenate(feats, axis=0).astype(np.float32)


def run_mil_on_features(features: np.ndarray, model_name: str, seed_choice: str, ckpt_dir: Path) -> dict:
    import torch

    spec = MODEL_SPECS[model_name]
    if features.ndim != 2 or features.shape[1] != spec["feat_dim"]:
        raise ValueError(
            f"Dimensi fitur ({features.shape}) tidak cocok untuk {model_name} "
            f"(membutuhkan N × {spec['feat_dim']})."
        )

    if seed_choice == "Ensemble 3 Seed (42, 43, 44)":
        seeds = [42, 43, 44]
    elif seed_choice == "Seed Representatif (Default)":
        seeds = [spec["rep_seed"]]
    else:
        seeds = [int(seed_choice.split()[-1])]

    h = torch.from_numpy(features.astype(np.float32))
    probs = []
    atts = []
    with torch.no_grad():
        for s in seeds:
            ckpt_file = ckpt_dir / f"{spec['ckpt_prefix']}_seed{s}.pt"
            mil = load_mil_checkpoint(spec["agg"], spec["feat_dim"], str(ckpt_file))
            logit, att = mil(h)
            probs.append(float(torch.sigmoid(logit).item()))
            atts.append(att.cpu().numpy())

    prob_mean = float(np.mean(probs))
    att_mean = np.mean(np.stack(atts, axis=0), axis=0)
    n = len(att_mean)
    if n > 1:
        eps = 1e-12
        entropy = float(-np.sum(att_mean * np.log(att_mean + eps)) / np.log(n))
    else:
        entropy = 0.0
    k5 = max(1, int(np.ceil(0.05 * n)))
    top5_mass = float(np.sort(att_mean)[::-1][:k5].sum())

    return {
        "model": model_name,
        "seeds": seeds,
        "prob_mutant": prob_mean,
        "probs_per_seed": probs,
        "attention": att_mean,
        "n_patches": n,
        "entropy": entropy,
        "top5_mass": top5_mass,
    }


def _render_prediction_result(res: dict, threshold: float, patch_items: list[tuple[str, np.ndarray]] | None = None):
    prob = res["prob_mutant"]
    is_mutant = prob >= threshold
    pred_str = "EGFR MUTANT" if is_mutant else "EGFR WILDTYPE"
    badge_col = ORANGE if is_mutant else NAVY
    seeds_str = ", ".join(str(s) for s in res["seeds"])

    st.markdown(
        f'<div style="background:linear-gradient(135deg,rgba(15,23,42,.92),rgba(30,58,138,.65));'
        f'border:1.5px solid {badge_col};border-left:7px solid {badge_col};border-radius:16px;'
        f'padding:1.25rem 1.5rem;margin:.7rem 0 1rem 0">'
        f'<div style="font-size:.85rem;opacity:.85">Hasil Prediksi · <b>{res["model"]}</b> (seed {seeds_str})</div>'
        f'<div style="font-size:1.85rem;font-weight:800;color:{badge_col};margin:.2rem 0">{pred_str}</div>'
        f'<div style="font-size:.95rem">Probabilitas Mutan: <b>{prob:.4f} ({prob*100:.2f}%)</b> · '
        f'Ambang keputusan: <b>{threshold:.2f}</b></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("P(EGFR Mutant)", f"{prob:.3f}", "≥ ambang → Mutant" if is_mutant else "< ambang → Wildtype", delta_color="off")
    c2.metric("P(EGFR Wildtype)", f"{1.0 - prob:.3f}")
    c3.metric("Jumlah Patch (Bag)", f"{res['n_patches']:,}")
    c4.metric("Entropi Atensi", f"{res['entropy']:.3f}", f"Top-5% massa: {res['top5_mass']:.3f}", delta_color="off")

    g1, g2 = st.columns([1, 1.25])
    with g1:
        fig_g = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob * 100.0,
                number={"suffix": "%", "font": {"size": 34}},
                title={"text": "Skor Probabilitas EGFR Mutant"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": badge_col},
                    "steps": [
                        {"range": [0, threshold * 100.0], "color": "rgba(59,130,246,0.18)"},
                        {"range": [threshold * 100.0, 100], "color": "rgba(245,158,11,0.20)"},
                    ],
                    "threshold": {
                        "line": {"color": RED, "width": 3},
                        "thickness": 0.85,
                        "value": threshold * 100.0,
                    },
                },
            )
        )
        fig_g.update_layout(height=270, margin=dict(l=20, r=20, t=45, b=15))
        st.plotly_chart(fig_g, width="stretch")

    with g2:
        att = res["attention"]
        order = np.argsort(att)[::-1]
        top_n = min(40, len(att))
        top_idx = order[:top_n]
        labels = [patch_items[i][0] if patch_items and i < len(patch_items) else f"Patch #{i+1}" for i in top_idx]
        fig_a = go.Figure(
            go.Bar(
                x=list(range(1, top_n + 1)),
                y=att[top_idx],
                marker_color=MODEL_SPECS[res["model"]]["color"],
                hovertext=[f"{lbl} · bobot={att[i]:.5f}" for lbl, i in zip(labels, top_idx)],
                hoverinfo="text",
            )
        )
        fig_a.update_layout(
            height=270,
            title=f"Distribusi Bobot Atensi MIL (Top-{top_n} Patch)",
            xaxis_title="Peringkat Patch",
            yaxis_title="Bobot Atensi (a_k)",
            margin=dict(l=10, r=10, t=45, b=15),
        )
        st.plotly_chart(fig_a, width="stretch")

    if patch_items and len(patch_items) > 0:
        st.markdown("**🔍 Patch dengan Bobot Atensi Tertinggi (Paling Berkontribusi pada Prediksi)**")
        att = res["attention"]
        order = np.argsort(att)[::-1]
        k_show = min(4, len(patch_items))
        pcols = st.columns(k_show)
        for col, idx in zip(pcols, order[:k_show]):
            pname, prgb = patch_items[idx]
            col.image(prgb, caption=f"{pname}\nAtensi: {att[idx]:.4f}", width="stretch")


# ==============================================================================
# HALAMAN 2: PREDIKSI MUTASI EGFR (3 OPSI BACKBONE/MODEL)
# ==============================================================================
def page_prediction():
    st.title("🔮 Prediksi Status Mutasi EGFR")
    st.caption(
        "Inferensi status mutasi EGFR (Mutant vs Wildtype) menggunakan 3 opsi arsitektur penelitian: "
        "Swin-T + ABMIL, Swin-T + CLAM-SB, dan DenseNet201 + ABMIL."
    )

    ckpt_dir = _find_ckpt_dir()
    if ckpt_dir is None:
        st.warning(
            "Folder checkpoint `.pt` tidak ditemukan di `Hasil_Skenario_v3/checkpoints` atau `streamlit_app/checkpoints`."
        )
        return

    # Panel Pemilihan 3 Opsi Backbone/Model
    with st.container(border=True):
        c1, c2, c3 = st.columns([1.6, 1.2, 1.0])
        selected_model = c1.selectbox(
            "Pilih Opsi Backbone & Agregator (3 Opsi Model)",
            list(MODEL_SPECS.keys()),
            index=0,
            help="Pilih salah satu dari 3 arsitektur yang diuji pada penelitian.",
        )
        seed_choice = c2.selectbox(
            "Checkpoint Seed",
            ["Seed Representatif (Default)", "Ensemble 3 Seed (42, 43, 44)", "Seed 42", "Seed 43", "Seed 44"],
            index=0,
        )
        threshold = c3.slider("Ambang Keputusan", 0.10, 0.90, 0.50, 0.05)

        spec = MODEL_SPECS[selected_model]
        compare_all = st.checkbox(
            "Bandingkan hasil prediksi ketiga opsi model sekaligus (Swin-T+ABMIL, Swin-T+CLAM-SB, DenseNet201+ABMIL)",
            value=False,
        )
        st.caption(
            f"Arsitektur aktif: **{selected_model}** · Ekstraktor fitur: **{spec['backbone_label']}** · "
            f"Seed representatif: **{spec['rep_seed']}** · Ambang standar: **0,50**"
        )

    tab_img, tab_feat, tab_demo = st.tabs([
        "🖼️ Unggah Citra Patch / ROI / ZIP",
        "📦 Unggah Fitur Embedding (.h5 / .npy)",
        "🧪 Demo Cepat (Sampel Bawaan)",
    ])

    # ---------------- TAB 1: UNGGAH CITRA / ZIP ----------------
    with tab_img:
        _note(
            "Unggah satu atau beberapa patch histopatologi H&E (<code>.png</code>, <code>.jpg</code>, <code>.tif</code>), "
            "citra potongan jaringan berukuran besar (otomatis dipotong menjadi grid 224×224 piksel), "
            "atau arsip <code>.zip</code> berisi kumpulan patch."
        )
        opt1, opt2 = st.columns(2)
        use_macenko = opt1.checkbox("Terapkan normalisasi warna Macenko terlebih dahulu", value=True)
        auto_tile = opt2.checkbox("Potong otomatis citra besar (> 320×320) menjadi grid patch 224×224", value=True)

        uploads = st.file_uploader(
            "Pilih berkas citra patch atau ZIP patch",
            type=["png", "jpg", "jpeg", "tif", "tiff", "zip"],
            accept_multiple_files=True,
        )

        if uploads and st.button("🚀 Jalankan Prediksi Citra", type="primary", key="btn_pred_img"):
            raw_patches: list[tuple[str, np.ndarray]] = []
            for up in uploads:
                fname = up.name
                data = up.read()
                if fname.lower().endswith(".zip"):
                    with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
                        img_members = [
                            m for m in zf.namelist()
                            if Path(m).suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff")
                        ][:256]
                        for m in img_members:
                            try:
                                im = Image.open(io.BytesIO(zf.read(m)))
                                raw_patches.extend(
                                    [(f"{Path(m).stem}", p) for _, p in extract_patches_from_pil(im, tile_large=False)]
                                )
                            except Exception:
                                continue
                else:
                    im = Image.open(io.BytesIO(data))
                    extracted = extract_patches_from_pil(im, tile_large=auto_tile)
                    for sub_name, p in extracted:
                        lbl = Path(fname).stem if len(extracted) == 1 else f"{Path(fname).stem}_{sub_name}"
                        raw_patches.append((lbl, p))

            if not raw_patches:
                st.error("Tidak ada patch citra valid yang berhasil dibaca.")
            else:
                proc_patches: list[tuple[str, np.ndarray]] = []
                n_mac_ok = 0
                for pname, prgb in raw_patches:
                    if use_macenko:
                        norm_rgb, ok = apply_macenko_safe(prgb)
                        n_mac_ok += int(ok)
                        proc_patches.append((pname, norm_rgb))
                    else:
                        proc_patches.append((pname, prgb))

                t0 = time.perf_counter()
                models_to_run = list(MODEL_SPECS.keys()) if compare_all else [selected_model]
                feat_cache: dict[str, np.ndarray] = {}
                results: dict[str, dict] = {}

                with st.spinner("Mengekstraksi fitur dengan backbone beku & menjalankan agregator MIL..."):
                    for mname in models_to_run:
                        bb = MODEL_SPECS[mname]["backbone"]
                        if bb not in feat_cache:
                            feat_cache[bb] = extract_features_batch([p for _, p in proc_patches], bb)
                        results[mname] = run_mil_on_features(feat_cache[bb], mname, seed_choice, ckpt_dir)
                dt = (time.perf_counter() - t0) * 1000.0

                st.success(
                    f"Inferensi selesai dalam {dt:,.0f} ms pada {len(proc_patches)} patch "
                    + (f"(Macenko aktif pada {n_mac_ok}/{len(proc_patches)} patch)." if use_macenko else "(tanpa Macenko).")
                )

                _render_prediction_result(results[selected_model], threshold, proc_patches)

                if compare_all and len(results) > 1:
                    st.subheader("Perbandingan Ketiga Opsi Model pada Input yang Sama")
                    cmp_rows = []
                    for mname, r in results.items():
                        pm = r["prob_mutant"]
                        cmp_rows.append({
                            "Model": mname,
                            "Backbone": MODEL_SPECS[mname]["backbone_label"],
                            "Seed": ", ".join(map(str, r["seeds"])),
                            "P(Mutant)": round(pm, 4),
                            "Prediksi": "EGFR Mutant" if pm >= threshold else "EGFR Wildtype",
                            "Entropi Atensi": round(r["entropy"], 4),
                        })
                    st.dataframe(pd.DataFrame(cmp_rows), hide_index=True, width="stretch")

    # ---------------- TAB 2: UNGGAH FITUR H5 / NPY ----------------
    with tab_feat:
        _note(
            f"Unggah matriks fitur patch hasil ekstraksi: ukuran <code>(N, 768)</code> untuk <b>Swin-T</b> "
            f"atau <code>(N, 1920)</code> untuk <b>DenseNet201</b> dalam format <code>.h5</code> (dataset <code>features</code>), "
            f"<code>.npy</code>, atau <code>.pt</code>."
        )
        up_feat = st.file_uploader("Pilih berkas fitur (.h5, .hdf5, .npy, .pt)", type=["h5", "hdf5", "npy", "pt"])
        if up_feat is not None and st.button("🚀 Jalankan Prediksi dari Fitur", type="primary", key="btn_pred_feat"):
            raw = up_feat.read()
            ext = Path(up_feat.name).suffix.lower()
            try:
                if ext in (".h5", ".hdf5"):
                    import h5py
                    with h5py.File(io.BytesIO(raw), "r") as hf:
                        key = "features" if "features" in hf else list(hf.keys())[0]
                        feats = np.array(hf[key], dtype=np.float32)
                elif ext == ".npy":
                    feats = np.load(io.BytesIO(raw)).astype(np.float32)
                else:
                    import torch
                    obj = torch.load(io.BytesIO(raw), map_location="cpu")
                    if isinstance(obj, dict):
                        obj = obj.get("features", next(iter(obj.values())))
                    feats = obj.detach().cpu().numpy().astype(np.float32)

                if feats.ndim == 1:
                    feats = feats.reshape(1, -1)

                # Cek kecocokan dimensi fitur dengan model terpilih
                target_dim = MODEL_SPECS[selected_model]["feat_dim"]
                if feats.shape[1] != target_dim:
                    compatible = [m for m, s in MODEL_SPECS.items() if s["feat_dim"] == feats.shape[1]]
                    st.warning(
                        f"Berkas fitur berdimensi `{feats.shape}` tidak sesuai dengan `{selected_model}` (`{target_dim}`-d). "
                        + (f"Otomatis menjalankan model yang kompatibel: **{', '.join(compatible)}**." if compatible else "")
                    )
                    for mname in compatible:
                        res = run_mil_on_features(feats, mname, seed_choice, ckpt_dir)
                        _render_prediction_result(res, threshold)
                else:
                    res = run_mil_on_features(feats, selected_model, seed_choice, ckpt_dir)
                    _render_prediction_result(res, threshold)
                    if compare_all and target_dim == 768:
                        other_m = "Swin-T + CLAM-SB" if selected_model == "Swin-T + ABMIL" else "Swin-T + ABMIL"
                        res_o = run_mil_on_features(feats, other_m, seed_choice, ckpt_dir)
                        st.info(
                            f"Pembanding sesama fitur Swin-T (768-d) — **{other_m}**: "
                            f"P(Mutant) = **{res_o['prob_mutant']:.4f}** → "
                            f"**{'EGFR Mutant' if res_o['prob_mutant'] >= threshold else 'EGFR Wildtype'}**"
                        )
            except Exception as exc:
                st.error(f"Gagal memproses berkas fitur: {exc}")

    # ---------------- TAB 3: DEMO CEPAT SAMPEL BAWAAN ----------------
    with tab_demo:
        _note(
            "Uji langsung pipeline inferensi PyTorch (Backbone Beku + MIL Checkpoint) menggunakan "
            "sampel patch TCGA-LUAD bawaan di folder <code>assets/macenko_samples</code> tanpa perlu mengunggah file."
        )
        idx_path = ASSETS / "macenko_samples" / "index.json"
        if not idx_path.exists():
            st.info("Sampel bawaan belum tersedia di `assets/macenko_samples/index.json`.")
        else:
            items = json.loads(idx_path.read_text())
            slide_map = {f"{it['slide'][:12]} · Label asli: {it['label']} ({it['split']})": it for it in items}
            pick_lbl = st.selectbox("Pilih sampel slide bawaan", list(slide_map.keys()))
            it = slide_map[pick_lbl]

            sample_patches: list[tuple[str, np.ndarray]] = []
            base_dir = idx_path.parent
            for k, pair in enumerate(it.get("pairs", [])):
                p_norm = base_dir / pair["norm"]
                if p_norm.exists():
                    rgb = np.array(Image.open(p_norm).convert("RGB").resize((224, 224)))
                    sample_patches.append((f"patch_{k+1}", rgb))

            if sample_patches:
                pcols = st.columns(len(sample_patches))
                for c, (nm, prgb) in zip(pcols, sample_patches):
                    c.image(prgb, caption=f"{nm} (Macenko)", width="stretch")

                if st.button("⚡ Jalankan Inferensi Live pada Sampel Ini", type="primary", key="btn_demo"):
                    models_to_run = list(MODEL_SPECS.keys()) if compare_all else [selected_model]
                    feat_cache = {}
                    results = {}
                    with st.spinner("Menjalankan ekstraksi fitur & inferensi MIL..."):
                        for mname in models_to_run:
                            bb = MODEL_SPECS[mname]["backbone"]
                            if bb not in feat_cache:
                                feat_cache[bb] = extract_features_batch([p for _, p in sample_patches], bb)
                            results[mname] = run_mil_on_features(feat_cache[bb], mname, seed_choice, ckpt_dir)

                    _render_prediction_result(results[selected_model], threshold, sample_patches)
                    st.caption(
                        "Catatan: Sampel bawaan hanya berisi 4 patch contoh per slide untuk demonstrasi pipeline inferensi "
                        "(sedangkan evaluasi penuh pada skripsi memakai seluruh ribuan patch per WSI)."
                    )
                    if compare_all and len(results) > 1:
                        st.subheader("Perbandingan Ketiga Opsi Model pada Sampel Ini")
                        st.dataframe(
                            pd.DataFrame([
                                {
                                    "Model": m,
                                    "Backbone": MODEL_SPECS[m]["backbone_label"],
                                    "P(Mutant)": round(r["prob_mutant"], 4),
                                    "Prediksi": "EGFR Mutant" if r["prob_mutant"] >= threshold else "EGFR Wildtype",
                                    "Entropi Atensi": round(r["entropy"], 4),
                                }
                                for m, r in results.items()
                            ]),
                            hide_index=True,
                            width="stretch",
                        )
