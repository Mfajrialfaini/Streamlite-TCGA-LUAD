"""Dashboard hasil 5 skenario pengujian: TCGA-LUAD, prediksi mutasi EGFR (Swin-T / DenseNet201 + ABMIL / CLAM).

Jalankan:  streamlit run app.py
Data hasil: data/Hasil_5_Skenario_v3.xlsx  (keluaran sel akhir notebook TCGA_LUAD_5_Skenario_Pengujian_v3.ipynb)
"""
import inspect, io, json, re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from extra_pages import page_failed_slides, page_prediction

# --- kompatibilitas Streamlit lama (Python 3.9 -> Streamlit <= 1.50) dan baru -----------------
from streamlit.delta_generator import DeltaGenerator as _DG


def _style(fig):
    grid = "rgba(150,170,200,.18)"
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter, Segoe UI, sans-serif", size=13),
                      colorway=["#3B82F6", "#A78BFA", "#F59E0B", "#22C55E", "#EF4444", "#14B8A6"],
                      hoverlabel=dict(font_size=13))
    fig.update_xaxes(gridcolor=grid, zerolinecolor=grid, linecolor=grid)
    fig.update_yaxes(gridcolor=grid, zerolinecolor=grid, linecolor=grid)


def _compat(name):
    orig = getattr(_DG, name)
    try:
        has_width = "width" in inspect.signature(orig).parameters
    except (TypeError, ValueError):
        has_width = False

    def f(self, *a, **k):
        if name == "plotly_chart" and a and hasattr(a[0], "update_layout"):
            _style(a[0])
        if k.get("width") == "stretch" and not has_width:
            k = dict(k)
            k.pop("width")
            k["use_container_width"] = True
        return orig(self, *a, **k)
    setattr(_DG, name, f)
    setattr(st, name, lambda *a, _f=f, **k: _f(st._main, *a, **k))


for _n in ("plotly_chart", "dataframe", "image"):
    _compat(_n)


st.set_page_config(page_title="TCGA-LUAD EGFR · Hasil 5 Skenario", page_icon="🧬", layout="wide")

BASE = Path(__file__).parent
XLSX = BASE / "data" / "Hasil_5_Skenario_v3.xlsx"
DATA = BASE / "data"
ASSETS = BASE / "assets"
NAVY, LIGHT, ORANGE, GREEN, RED = "#3B82F6", "#A78BFA", "#F59E0B", "#22C55E", "#EF4444"   # ABMIL, CLAM, DenseNet/Mutan, benar, salah

st.markdown("""
<style>
.block-container{padding-top:1.4rem;max-width:1280px}
h1{font-weight:800;letter-spacing:-.5px}
h2,h3{font-weight:700;color:#8FB8FF}
h2{border-bottom:2px solid rgba(143,184,255,.25);padding-bottom:.3rem;margin-top:1.6rem}
/* hero */
.hero{background:linear-gradient(135deg,#0F172A 0%,#1E3A8A 55%,#6D28D9 100%);padding:1.7rem 1.9rem;border-radius:18px;
 margin-bottom:1.1rem;border:1px solid rgba(255,255,255,.12);box-shadow:0 10px 30px rgba(30,58,138,.35)}
.hero h1{color:#fff !important;margin:0 0 .35rem 0;font-size:2rem}
.hero p{margin:0 0 .8rem 0;color:#E2E8F8;opacity:.95}
.badge{display:inline-block;background:rgba(255,255,255,.14);color:#fff;border:1px solid rgba(255,255,255,.25);
 border-radius:999px;padding:.18rem .75rem;margin:0 .35rem .3rem 0;font-size:.8rem}
/* alur */
.flow{display:flex;flex-wrap:wrap;align-items:center;gap:.4rem;margin:.4rem 0 1rem}
.chip{background:rgba(110,168,254,.14);border:1px solid rgba(110,168,254,.45);color:inherit;border-radius:999px;padding:.32rem .85rem;font-size:.85rem}
.chip.hl{background:linear-gradient(90deg,#F59E0B,#EF4444);color:#fff;border-color:transparent;font-weight:600}
.arrow{color:#8FB8FF}
/* kotak catatan */
.note{background:rgba(110,168,254,.10);border:1px solid rgba(110,168,254,.25);border-left:5px solid #6EA8FE;
 color:inherit;padding:.75rem 1rem;border-radius:10px;margin:.6rem 0}
/* kartu metrik */
div[data-testid="stMetric"]{background:linear-gradient(160deg,rgba(110,168,254,.13),rgba(167,139,250,.08));
 border:1px solid rgba(110,168,254,.28);border-left:4px solid #6EA8FE;border-radius:14px;padding:.8rem 1rem;
 box-shadow:0 4px 14px rgba(0,0,0,.18)}
div[data-testid="stMetricValue"]{font-weight:800}
/* sidebar */
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#0E1730 0%,#0B1220 100%);border-right:1px solid rgba(110,168,254,.18)}
section[data-testid="stSidebar"] div[role="radiogroup"]{gap:.25rem}
section[data-testid="stSidebar"] div[role="radiogroup"] > label{padding:.55rem .8rem;border-radius:10px;border:1px solid transparent;width:100%}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover{background:rgba(110,168,254,.12)}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked){background:linear-gradient(90deg,rgba(59,130,246,.35),rgba(167,139,250,.25));border-color:rgba(110,168,254,.55)}
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child{display:none}
.brand{font-size:1.15rem;font-weight:800;color:#fff;margin-bottom:.15rem}
.brand small{display:block;font-weight:400;font-size:.75rem;color:#9FB3D1;margin-top:.1rem}
/* tab */
button[data-baseweb="tab"]{font-weight:600}
button[data-baseweb="tab"][aria-selected="true"]{color:#8FB8FF}
div[data-baseweb="tab-highlight"]{background:linear-gradient(90deg,#3B82F6,#A78BFA);height:3px}
/* kontainer berbingkai */
div[data-testid="stVerticalBlockBorderWrapper"]{border-radius:14px}
</style>""", unsafe_allow_html=True)

PAGES = ["🏠 Home", "1️⃣ Skenario 1 · ABMIL vs CLAM", "2️⃣ Skenario 2 · Swin-T vs DenseNet201",
         "3️⃣ Skenario 3 · Hyperparameter", "4️⃣ Skenario 4 · Efisiensi Komputasi",
         "5️⃣ Skenario 5 · Uji Signifikansi", "✅ Kesimpulan",
         "❌ Slide Gagal Uji", "🔮 Prediksi (3 Backbone)"]
AUC_COLS = ["AUROC_Training", "AUROC_Val_fold", "AUROC_OOF", "AUROC_Uji"]
AUC_LAB = ["Training", "Val fold", "OOF", "Uji"]
OTHER = ["Sensitivitas", "Spesifisitas", "Presisi", "F1", "AUPRC", "Akurasi_Seimbang"]


# ------------------------------------------------------------------ util
def pretty(c):
    return str(c).replace("_", " ")


def pm(x):
    """'0.938 ± 0.058' -> (0.938, 0.058); angka biasa -> (x, 0)."""
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x), 0.0
    s = str(x).replace("−", "-")
    try:
        if "±" in s:
            a, b = s.split("±")
            return float(a), float(b)
        return float(s), 0.0
    except ValueError:
        return float("nan"), 0.0


def ci3(x):
    """'0.837 [0.645–0.975]' -> (0.837, 0.645, 0.975)."""
    n = re.findall(r"-?\d+(?:\.\d+)?", str(x).replace("−", "-").replace("–", " "))
    if len(n) >= 3:
        return float(n[0]), float(n[-2]), float(n[-1])
    return float("nan"), float("nan"), float("nan")


def mcolor(name):
    n = str(name)
    if "Dense" in n:
        return ORANGE
    if "CLAM" in n:
        return LIGHT
    return NAVY


def find_col(df, *keys):
    for c in df.columns:
        if all(k.lower() in str(c).lower() for k in keys):
            return c
    return None


def has(df, cols):
    return df is not None and all(c in df.columns for c in cols)


def mval(df, model, col):
    r = df[df["Model"] == model]
    return pm(r.iloc[0][col]) if len(r) and col in df.columns else (float("nan"), 0.0)


def fmt(v, d=3):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def show_figs(prefixes, title="Gambar asli dari notebook"):
    d = ASSETS / "figures"
    files = [f for p in prefixes for f in sorted(d.glob(f"{p}*.png"))] if d.exists() else []
    if files:
        with st.expander(f"🖼️ {title}"):
            for f in files:
                st.image(str(f), caption=f.name, width="stretch")


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner=False)
def read_book(src):
    xl = pd.ExcelFile(src if isinstance(src, (str, Path)) else io.BytesIO(src))
    return {n: xl.parse(n) for n in xl.sheet_names}


@st.cache_data(show_spinner=False)
def read_csv(name):
    p = DATA / name
    return pd.read_csv(p) if p.exists() else None


def get_book():
    if XLSX.exists():
        return read_book(str(XLSX))
    st.sidebar.warning("File data/Hasil_5_Skenario_v3.xlsx belum ada.")
    up = st.sidebar.file_uploader("Unggah Hasil_5_Skenario_v3.xlsx", type=["xlsx"])
    if up is None:
        st.title("🧬 TCGA-LUAD · Hasil 5 Skenario")
        st.info("Salin **Hasil_5_Skenario_v3.xlsx** dari folder Drive *Hasil_Skenario_v3* ke folder `data/`, "
                "atau unggah lewat sidebar.")
        st.stop()
    return read_book(up.getvalue())


# ------------------------------------------------------------------ chart helpers
def bar_pm(df, cols, labels, ymax=1.05, ymin=0.0, height=380):
    fig = go.Figure()
    for _, r in df.iterrows():
        v = [pm(r[c]) for c in cols]
        fig.add_bar(name=r["Model"], x=labels, y=[a for a, _ in v], marker_color=mcolor(r["Model"]),
                    error_y=dict(type="data", array=[b for _, b in v], visible=True),
                    text=[fmt(a) for a, _ in v], textposition="inside", insidetextanchor="end",
                    textfont=dict(color="white", size=11))
    fig.update_layout(barmode="group", height=height, yaxis=dict(range=[ymin, ymax]),
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.12, x=0))
    return fig


def cards(df, col, label, delta_col=None):
    cs = st.columns(len(df))
    for c, (_, r) in zip(cs, df.iterrows()):
        m, s = pm(r[col])
        c.metric(f"{r['Model']}", fmt(m), f"± {s:.3f} (SD antar-seed)", delta_color="off")
    return


# ------------------------------------------------------------------ PAGE: HOME
def page_home(book):
    st.markdown('<div class="hero"><h1>🧬 Prediksi Mutasi EGFR pada WSI TCGA-LUAD</h1>'
                '<p>Swin Transformer (Swin-T) vs DenseNet201 dengan agregator ABMIL dan CLAM-SB</p>'
                '<span class="badge">200 WSI</span><span class="badge">5-fold CV × 3 seed</span>'
                '<span class="badge">5 skenario pengujian</span><span class="badge">Mutan vs Wildtype</span></div>', unsafe_allow_html=True)

    st.subheader("Alur penelitian")
    steps = ["WSI TCGA-LUAD (.svs)", "Deteksi jaringan", "Patch 224×224", "Quality control", "Macenko",
             "Fitur beku: Swin-T 768-d / DenseNet201 1920-d", "Agregator MIL: ABMIL / CLAM-SB",
             "Prediksi: Mutan vs Wildtype"]
    html = '<div class="flow">' + '<span class="arrow">➜</span>'.join(
        f'<span class="chip{" hl" if s in ("Macenko",) else ""}">{s}</span>' for s in steps) + "</div>"
    st.markdown(html, unsafe_allow_html=True)

    fs = read_csv("features_summary.csv")
    st.subheader("Data yang digunakan")
    if fs is not None:
        ct = fs.groupby(["split", "label"]).size().unstack(fill_value=0)
        dev, tst = ct.loc["train"], ct.loc["test"]
        c = st.columns(5)
        c[0].metric("Total WSI", int(len(fs)))
        c[1].metric("Data latih/validasi (CV)", int(dev.sum()), f"{int(dev.get('Mutant', 0))} mutan · {int(dev.get('Wildtype', 0))} wildtype", delta_color="off")
        c[2].metric("Data uji independen", int(tst.sum()), f"{int(tst.get('Mutant', 0))} mutan · {int(tst.get('Wildtype', 0))} wildtype", delta_color="off")
        c[3].metric("Total patch", f"{int(fs.n_patches.sum()):,}")
        c[4].metric("Rerata patch / WSI", f"{fs.n_patches.mean():,.0f}")

        l, r = st.columns([1, 1.4])
        with l:
            d = fs.assign(Subset=fs.split.map({"train": "Latih/validasi (CV)", "test": "Uji independen"}))
            g = d.groupby(["Subset", "label"]).size().reset_index(name="WSI")
            fig = px.bar(g, x="Subset", y="WSI", color="label", text="WSI", barmode="stack",
                         color_discrete_map={"Mutant": ORANGE, "Wildtype": NAVY}, height=340)
            fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), legend_title_text="", title="Komposisi kelas")
            st.plotly_chart(fig, width="stretch")
        with r:
            fig = px.box(d, x="Subset", y="n_patches", color="label", points="all", log_y=True,
                         color_discrete_map={"Mutant": ORANGE, "Wildtype": NAVY}, height=340,
                         labels={"n_patches": "Jumlah patch per WSI (skala log)"}, hover_data=["slide"])
            fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), legend_title_text="", title="Sebaran jumlah patch per WSI")
            st.plotly_chart(fig, width="stretch")
        st.caption(f"Jumlah patch per WSI: minimum {int(fs.n_patches.min()):,} · maksimum {int(fs.n_patches.max()):,}. "
                   "Satu WSI per pasien; label EGFR Mutant atau Wildtype.")
    else:
        st.info("data/features_summary.csv tidak ditemukan.")

    fold = book.get("CV_komposisi_fold")
    with st.expander("📑 Komposisi 5-fold cross-validation (tingkat pasien)", expanded=False):
        if fold is not None:
            st.dataframe(fold, hide_index=True, width="stretch")
        else:
            st.info("Sheet CV_komposisi_fold tidak ada.")

    st.subheader("Contoh data: normalisasi warna Macenko")
    gallery_macenko()

    st.subheader("Lima skenario pengujian")
    st.dataframe(pd.DataFrame([
        ["1", "Model utama", "Swin-T + ABMIL vs Swin-T + CLAM"],
        ["2", "Perbandingan dengan CNN", "Swin-T terbaik vs DenseNet201 (agregator sama)"],
        ["3", "Sensitivitas hyperparameter", "Learning rate, optimizer, batch size"],
        ["4", "Efisiensi komputasi", "Parameter, FLOPs, waktu inferensi, memori GPU"],
        ["5", "Uji signifikansi statistik", "DeLong, McNemar, bootstrap 95% CI"]],
        columns=["No", "Skenario", "Yang dibandingkan"]), hide_index=True, width="stretch")

    cfg = book.get("Konfigurasi")
    with st.expander("⚙️ Konfigurasi pelatihan"):
        if cfg is not None:
            st.dataframe(cfg, hide_index=True, width="stretch")
        note("Fitur beku → agregator MIL berbasis atensi · loss BCE dengan pos_weight · AdamW dengan warm-up 5 epoch "
             "lalu cosine · batch size 1 · maksimum 50 epoch · early stopping patience 10 · ambang klasifikasi 0,5 · "
             "model final dilatih ulang pada 160 WSI lalu diuji sekali pada 40 WSI uji.")


def gallery_macenko():
    d = ASSETS / "macenko_samples"
    found = sorted(d.rglob("index.json")) if d.exists() else []
    note("Macenko memisahkan warna Hematoxylin dan Eosin lalu menyamakannya dengan satu slide referensi "
         "(parameter: Io = 240, α = 1, β = 0,15). Referensi dipilih sekali dari slide <b>latih</b> agar tidak ada kebocoran data.")
    if not found:
        st.info("Contoh patch belum tersedia. Buat dulu dengan `tools/make_macenko_samples.py` "
                "(lihat README), lalu taruh hasilnya di folder di bawah ini.")
        st.code(f"Folder yang dicari aplikasi:\n{d.resolve()}\n\nFile yang harus ada:\n{d.resolve() / 'index.json'}"
                f"\n\nIsi folder saat ini: {sorted(p.name for p in d.iterdir()) if d.exists() else 'folder belum ada'}")
        return
    idx = found[0]
    d = idx.parent
    items = json.loads(idx.read_text())
    if not items:
        st.info("index.json kosong.")
        return
    c1, c2 = st.columns([2, 1])
    labs = {f"{it['label']} · {it['slide'][:12]}": it for it in items}
    pick = c1.selectbox("Pilih slide contoh", list(labs))
    it = labs[pick]
    ref = d / "reference.png"
    if ref.exists():
        c2.image(str(ref), caption="Patch referensi warna", width=140)
    pairs = it["pairs"]
    cols = st.columns(len(pairs))
    for c, p in zip(cols, pairs):
        if (d / p["orig"]).exists():
            c.image(str(d / p["orig"]), caption="Sebelum", width="stretch")
        if (d / p["norm"]).exists():
            c.image(str(d / p["norm"]), caption="Sesudah Macenko", width="stretch")
    st.caption(f"Slide: {it['slide']} · label: {it['label']} · subset: {it['split']}")


# ------------------------------------------------------------------ PAGE S1 & S2
def page_compare(book, sheet_sum, sheet_seed, title, intro):
    st.title(title)
    st.caption(intro)
    df, ds = book.get(sheet_sum), book.get(sheet_seed)
    if df is None:
        st.error(f"Sheet {sheet_sum} tidak ditemukan.")
        return
    st.subheader("AUROC pada data uji (rerata ± SD, 3 seed)")
    cards(df, "AUROC_Uji", "AUROC Uji")

    try:
        a, b = df["Model"].iloc[0], df["Model"].iloc[1]
        ma, sa = mval(df, a, "AUROC_Uji"); mb, sb = mval(df, b, "AUROC_Uji")
        sens_a, _ = mval(df, a, "Sensitivitas"); sens_b, _ = mval(df, b, "Sensitivitas")
        better = a if ma >= mb else b
        note(f"<b>{better}</b> lebih tinggi pada AUROC uji ({fmt(max(ma, mb))} vs {fmt(min(ma, mb))}, selisih {abs(ma - mb):.3f}). "
             f"Sensitivitas: {a} {fmt(sens_a)} vs {b} {fmt(sens_b)}. "
             f"{'Selisih ini lebih kecil dari variasi antar-seed, jadi kedua model dapat dianggap setara.' if abs(ma - mb) < max(sa, sb) else 'Selisih ini lebih besar dari variasi antar-seed.'} "
             "Signifikansi statistik diuji di Skenario 5.")
    except Exception:
        pass

    t1, t2, t3 = st.tabs(["📊 Ringkasan", "🎲 Per seed", "📋 Tabel lengkap"])
    with t1:
        l, r = st.columns([1, 1.4])
        with l:
            st.markdown("**AUROC tiap tahap**")
            st.plotly_chart(bar_pm(df, AUC_COLS, AUC_LAB), width="stretch")
        with r:
            st.markdown("**Metrik klasifikasi di data uji (ambang 0,5)**")
            st.plotly_chart(bar_pm(df, OTHER, [pretty(c) for c in OTHER]), width="stretch")
        note("<b>Cara membaca AUROC:</b> Training = model final memprediksi ulang 160 WSI latih (indikator overfitting) · "
             "Val fold = rerata AUROC tiap fold validasi · OOF = prediksi 5 fold digabung · "
             "Uji = model final pada 40 WSI independen.")
    with t2:
        if ds is None:
            st.info(f"Sheet {sheet_seed} tidak ditemukan.")
        else:
            met = st.selectbox("Metrik", [c for c in ds.columns if c not in ("Model", "Seed", "Epoch_fold", "Epoch_akhir")],
                               index=list(ds.columns).index("AUROC_Uji") - 2 if "AUROC_Uji" in ds.columns else 0,
                               key=sheet_seed + "m")
            fig = px.line(ds, x="Seed", y=met, color="Model", markers=True, height=360,
                          color_discrete_map={m: mcolor(m) for m in ds["Model"].unique()})
            fig.update_traces(marker=dict(size=11), line=dict(width=2))
            fig.update_xaxes(type="category")
            st.plotly_chart(fig, width="stretch")
            st.dataframe(ds.round(3), hide_index=True, width="stretch")
    with t3:
        st.dataframe(df, hide_index=True, width="stretch")
    show_figs(["S1_"] if "S1" in sheet_sum else ["S2_"])


# ------------------------------------------------------------------ PAGE S3
def page_s3(book):
    st.title("3️⃣ Skenario 3 · Sensitivitas Hyperparameter")
    st.caption("Satu faktor diubah per kali (learning rate, optimizer, batch size); faktor lain tetap pada konfigurasi dasar "
               "(LR 2e-4, AdamW, batch size 1). Tiap konfigurasi dijalankan dengan 3 seed.")
    df, ds = book.get("S3_ringkasan"), book.get("S3_per_seed")
    if df is None:
        st.error("Sheet S3_ringkasan tidak ditemukan.")
        return
    metrics = [c for c in df.columns if c not in ("Model", "Faktor", "Konfigurasi", "Epoch_akhir")]
    c1, c2 = st.columns([1, 1])
    met = c1.selectbox("Metrik", metrics, index=metrics.index("AUROC_Uji") if "AUROC_Uji" in metrics else 0)
    models = list(df["Model"].unique())
    sel = c2.multiselect("Model", models, default=models)
    d = df[df["Model"].isin(sel)].copy()
    d["x"] = d["Konfigurasi"].astype(str).str.replace(r"^.*=\s*", "", regex=True)

    factors = list(dict.fromkeys(d["Faktor"]))
    names = {"lr": "Learning rate", "optimizer": "Optimizer", "batch_size": "Batch size"}
    tabs = st.tabs([f"🔧 {names.get(f, f)}" for f in factors] + ["🔥 Heatmap", "🎲 Per seed"])
    for t, f in zip(tabs, factors):
        with t:
            g = d[d["Faktor"] == f]
            fig = go.Figure()
            for m in g["Model"].unique():
                gm = g[g["Model"] == m]
                v = [pm(x) for x in gm[met]]
                fig.add_trace(go.Scatter(x=gm["x"], y=[a for a, _ in v], mode="lines+markers", name=m,
                                         line=dict(color=mcolor(m), width=3), marker=dict(size=10),
                                         error_y=dict(type="data", array=[b for _, b in v], visible=True)))
            fig.update_layout(height=380, yaxis_title=pretty(met),
                              xaxis_title=names.get(f, f), margin=dict(l=10, r=10, t=30, b=10),
                              legend=dict(orientation="h", y=1.12, x=0))
            if f != "lr":
                fig.update_xaxes(type="category")
            else:
                fig.update_xaxes(type="category")
            st.plotly_chart(fig, width="stretch")
            for m in g["Model"].unique():
                gm = g[g["Model"] == m]
                vals = [pm(x)[0] for x in gm[met]]
                if not np.all(np.isnan(vals)):
                    i = int(np.nanargmax(vals))
                    st.markdown(f"- **{m}**: {pretty(met)} tertinggi pada **{gm['x'].iloc[i]}** ({vals[i]:.3f}); "
                                f"terendah {np.nanmin(vals):.3f}.")
            show = g.drop(columns=["x"]).copy()
            st.dataframe(show, hide_index=True, width="stretch")
    with tabs[len(factors)]:
        mm = st.radio("Model", sel or models, horizontal=True, key="hm")
        g = df[df["Model"] == mm]
        cols = [c for c in ["AUROC_Val_fold", "AUROC_OOF", "AUROC_Uji", "Sensitivitas", "Spesifisitas", "F1", "AUPRC", "Akurasi_Seimbang"] if c in g.columns]
        z = np.array([[pm(r[c])[0] for c in cols] for _, r in g.iterrows()])
        lab = [f"{r['Faktor']}: {str(r['Konfigurasi']).split('= ')[-1]}" for _, r in g.iterrows()]
        fig = px.imshow(z, x=[pretty(c) for c in cols], y=lab, text_auto=".2f", color_continuous_scale="Blues",
                        aspect="auto", zmin=0.3, zmax=1.0, height=520)
        fig.update_layout(margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, width="stretch")
    with tabs[len(factors) + 1]:
        if ds is None:
            st.info("Sheet S3_per_seed tidak ditemukan.")
        else:
            pm_ = ds[ds["Model"].isin(sel)] if sel else ds
            if met in pm_.columns:
                pm_ = pm_.assign(Konf=pm_["Konfigurasi"].astype(str))
                fig = px.strip(pm_, x="Konf", y=met, color="Seed", facet_col="Model", height=420)
                fig.update_traces(marker=dict(size=10))
                fig.update_xaxes(tickangle=60, title="")
                st.plotly_chart(fig, width="stretch")
            with st.expander("Tabel per seed"):
                st.dataframe(ds.round(3), hide_index=True, width="stretch")
    show_figs(["S3_"], "Gambar asli: kurva, heatmap, dan konvergensi")


# ------------------------------------------------------------------ PAGE S4
def page_s4(book):
    st.title("4️⃣ Skenario 4 · Efisiensi Komputasi")
    df = book.get("S4_efisiensi")
    if df is None:
        st.error("Sheet S4_efisiensi tidak ditemukan.")
        return
    if has(df, ["Perangkat"]):
        st.caption(f"Perangkat: {df['Perangkat'].iloc[0]} · PyTorch {df.get('PyTorch', pd.Series(['-'])).iloc[0]} · CUDA {df.get('CUDA', pd.Series(['-'])).iloc[0]}")
    c_inf, c_par, c_mem = (find_col(df, "inferensi", "rerata"), find_col(df, "trainable"), find_col(df, "memori", "inferensi"))
    c_sd = find_col(df, "inferensi", "sd")
    cs = st.columns(len(df))
    for c, (_, r) in zip(cs, df.iterrows()):
        with c:
            st.markdown(f"**{r['Model']}**")
            if c_inf: st.metric("Inferensi per slide", f"{r[c_inf]:.2f} ms")
            if c_par: st.metric("Parameter trainable", f"{r[c_par]:.3f} juta")
            if c_mem: st.metric("Memori puncak inferensi", f"{r[c_mem]:,.0f} MB")

    def bar(col, title, err=None):
        fig = go.Figure(go.Bar(x=df["Model"], y=df[col], marker_color=[mcolor(m) for m in df["Model"]],
                               error_y=dict(type="data", array=df[err], visible=True) if err else None,
                               text=[f"{v:,.2f}" for v in df[col]], textposition="outside"))
        fig.update_layout(height=330, title=title, margin=dict(l=10, r=10, t=50, b=10),
                          yaxis=dict(range=[0, float(df[col].max()) * 1.35]))
        return fig

    t1, t2 = st.tabs(["📊 Grafik", "📋 Tabel lengkap"])
    with t1:
        a, b, c = st.columns(3)
        if c_inf: a.plotly_chart(bar(c_inf, "Waktu inferensi (ms/slide)", c_sd), width="stretch")
        if c_par: b.plotly_chart(bar(c_par, "Parameter trainable (juta)"), width="stretch")
        if c_mem: c.plotly_chart(bar(c_mem, "Memori puncak inferensi (MB)"), width="stretch")
        a, b, c = st.columns(3)
        g = find_col(df, "gflops", "total"); e = find_col(df, "ekstraksi", "ms", "rerata"); m2 = find_col(df, "memori", "ekstraksi")
        if g: a.plotly_chart(bar(g, "GFLOPs per patch (total)"), width="stretch")
        if e: b.plotly_chart(bar(e, "Ekstraksi fitur (ms/patch)"), width="stretch")
        if m2: c.plotly_chart(bar(m2, "Memori puncak ekstraksi (MB)"), width="stretch")
        note("Ekstraksi fitur hanya dilakukan <b>sekali</b> per slide; biaya yang berulang adalah inferensi agregator MIL. "
             "SD waktu inferensi besar karena jumlah patch per slide sangat bervariasi.")
    with t2:
        st.dataframe(df.set_index("Model").T, width="stretch")
    show_figs(["S4_"])


# ------------------------------------------------------------------ PAGE S5
def page_s5(book):
    st.title("5️⃣ Skenario 5 · Uji Signifikansi Statistik")
    st.caption("Perbandingan berpasangan pada 40 WSI uji yang sama. Seed representatif = seed dengan rerata AUROC validasi fold tertinggi. "
               "Bootstrap 2.000× untuk interval kepercayaan 95%.")
    ci, ts, q = book.get("S5_bootstrap_CI"), book.get("S5_uji_signifikansi"), book.get("Kualitatif")
    t1, t2, t3 = st.tabs(["🎯 Bootstrap CI", "⚖️ Uji signifikansi", "🔬 Tambahan: kualitatif atensi"])

    with t1:
        if ci is None:
            st.info("Sheet S5_bootstrap_CI tidak ditemukan.")
        else:
            mets = [c for c in ci.columns if c not in ("Model", "Seed")]
            met = st.selectbox("Metrik", mets, index=0)
            fig = go.Figure()
            for i, (_, r) in enumerate(ci.iterrows()):
                v, lo, hi = ci3(r[met])
                fig.add_trace(go.Scatter(x=[v], y=[f"{r['Model']} (seed {r['Seed']})"], mode="markers", name=r["Model"],
                                         marker=dict(size=13, color=mcolor(r["Model"])),
                                         error_x=dict(type="data", symmetric=False, array=[hi - v], arrayminus=[v - lo], thickness=3, width=8),
                                         hovertemplate=f"{v:.3f} [{lo:.3f}–{hi:.3f}]<extra></extra>"))
            fig.update_layout(height=300, showlegend=False, xaxis_title=f"{pretty(met)} (CI 95% bootstrap)",
                              margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, width="stretch")
            st.dataframe(ci, hide_index=True, width="stretch")
            note("CI yang lebar menunjukkan ketidakpastian akibat data uji kecil (40 WSI, 10 mutan). "
                 "CI yang saling tumpang-tindih menandakan perbedaan belum tentu nyata.")
    with t2:
        if ts is None:
            st.info("Sheet S5_uji_signifikansi tidak ditemukan.")
        else:
            cc = find_col(ts, "ci", "bootstrap"); cd = find_col(ts, "Δ", "auroc") or find_col(ts, "delta")
            cdl, cmn, cbo = find_col(ts, "p delong"), find_col(ts, "p mcnemar"), find_col(ts, "p bootstrap")
            for _, r in ts.iterrows():
                p_d = float(r[cdl]) if cdl else float("nan")
                p_m = float(r[cmn]) if cmn else float("nan")
                sig = (p_d < 0.05) or (p_m < 0.05)
                box = st.success if sig else st.warning
                box(f"**{r['Perbandingan']}** — ΔAUROC = {float(r[cd]):+.3f} · DeLong p = {p_d:.3f} · McNemar p = {p_m:.3f}"
                    + (f" · bootstrap p = {float(r[cbo]):.3f}" if cbo else "") + f" → **{'signifikan' if sig else 'belum signifikan (p ≥ 0,05)'}**")
            if cc and cd:
                fig = go.Figure()
                for _, r in ts.iterrows():
                    n = re.findall(r"-?\d+(?:\.\d+)?", str(r[cc]).replace("−", "-"))
                    lo, hi = float(n[0]), float(n[1]); v = float(r[cd])
                    fig.add_trace(go.Scatter(x=[v], y=[r["Perbandingan"]], mode="markers", marker=dict(size=13, color="#333"),
                                             error_x=dict(type="data", symmetric=False, array=[hi - v], arrayminus=[v - lo], thickness=3, width=8)))
                fig.add_vline(x=0, line_dash="dash", line_color=RED, annotation_text="tidak ada beda")
                fig.update_layout(height=260, showlegend=False, xaxis_title="ΔAUROC (CI 95% bootstrap)",
                                  margin=dict(l=10, r=10, t=30, b=10))
                st.plotly_chart(fig, width="stretch")
            st.dataframe(ts, hide_index=True, width="stretch")
            note("<b>DeLong</b> membandingkan AUROC berpasangan · <b>McNemar</b> (exact binomial, ambang 0,5) membandingkan kebenaran prediksi "
                 "(b = A benar & B salah, c = A salah & B benar) · <b>Bootstrap</b> memeriksa apakah CI ΔAUROC memuat 0. "
                 "Kolom Bonferroni bersifat informasi tambahan.")
    with t3:
        qual_tab(q)
    show_figs(["S5"])


def qual_tab(q):
    if q is None:
        st.info("Sheet Kualitatif tidak ditemukan.")
        return
    cm = q["hasil"].value_counts()
    c = st.columns(4)
    for col, k, name in zip(c, ["TP", "FN", "TN", "FP"], ["TP (mutan terdeteksi)", "FN (mutan terlewat)", "TN (wildtype benar)", "FP (wildtype salah)"]):
        col.metric(name, int(cm.get(k, 0)))
    colmap = {"TP": GREEN, "FN": RED, "TN": NAVY, "FP": ORANGE}
    l, r = st.columns(2)
    with l:
        s = q.sort_values("P_mutant", ascending=False).reset_index(drop=True)
        fig = px.bar(s, x=s.index, y="P_mutant", color="hasil", color_discrete_map=colmap, height=340,
                     hover_data=["wsi_id", "label"], labels={"x": "WSI uji (urut P_mutan)", "P_mutant": "P_mutan"})
        fig.add_hline(y=0.5, line_dash="dash", line_color="black")
        fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), xaxis=dict(showticklabels=False), legend_title_text="")
        st.plotly_chart(fig, width="stretch")
    with r:
        fig = px.scatter(q, x="P_mutant", y="entropi_atensi", color="hasil", color_discrete_map=colmap,
                         height=340, hover_data=["wsi_id", "n_patch"], size_max=12)
        fig.update_traces(marker=dict(size=11, line=dict(width=1, color="white")))
        fig.add_vline(x=0.5, line_dash="dash", line_color="black")
        fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), legend_title_text="")
        st.plotly_chart(fig, width="stretch")
    g = q.groupby("hasil").agg(Jumlah=("wsi_id", "count"), P_mutan=("P_mutant", "mean"), Entropi=("entropi_atensi", "mean"),
                               Top5pct=("massa_atensi_top5pct", "mean"), Median_patch=("n_patch", "median")).round(3)
    st.markdown("**Ringkasan per kelompok hasil**")
    st.dataframe(g, width="stretch")
    st.markdown("**Detail satu slide**")
    w = st.selectbox("Pilih WSI uji", q["wsi_id"].tolist(), format_func=lambda x: f"{x[:12]} · " + q.set_index("wsi_id").loc[x, "hasil"])
    r0 = q.set_index("wsi_id").loc[w]
    a, b, c2, d = st.columns(4)
    a.metric("P_mutan", f"{r0['P_mutant']:.3f}", f"label {r0['label']} → {r0['prediksi']}", delta_color="off")
    b.metric("Jumlah patch", f"{int(r0['n_patch']):,}")
    c2.metric("Entropi atensi", f"{r0['entropi_atensi']:.3f}")
    d.metric("Massa atensi top-5%", f"{r0['massa_atensi_top5pct']:.3f}")
    fig = go.Figure(go.Bar(x=["Tinggi", "Sedang", "Rendah"], y=[r0["pct_atensi_tinggi"], r0["pct_atensi_sedang"], r0["pct_atensi_rendah"]],
                           marker_color=[RED, ORANGE, LIGHT], text=[f"{r0[k]:.2f}%" for k in ["pct_atensi_tinggi", "pct_atensi_sedang", "pct_atensi_rendah"]], textposition="outside"))
    fig.update_layout(height=280, yaxis_title="% patch", margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, width="stretch")
    note("Atensi bersifat sangat jarang (sparse): hampir seluruh patch berada pada kategori atensi rendah. "
         "Entropi rendah / massa top-5% tinggi berarti atensi terkonsentrasi pada sedikit patch.")
    show_figs(["Kualitatif"], "Gambar asli: atensi dan contoh ubin")


# ------------------------------------------------------------------ PAGE KESIMPULAN
def page_conclusion(book):
    st.title("✅ Kesimpulan")
    s1, s2, ts, auc = book.get("S1_ringkasan"), book.get("S2_ringkasan"), book.get("S5_uji_signifikansi"), book.get("AUROC_train_val_oof_uji")
    try:
        nm = {"abmil": s1["Model"].iloc[0], "clam": s1["Model"].iloc[1], "dense": s2["Model"].iloc[1]}
        ua, _ = mval(s1, nm["abmil"], "AUROC_Uji"); uc, _ = mval(s1, nm["clam"], "AUROC_Uji")
        ud, _ = mval(s2, nm["dense"], "AUROC_Uji")
        sa, _ = mval(s2, nm["abmil"], "Sensitivitas"); sd_, _ = mval(s2, nm["dense"], "Sensitivitas")
        c = st.columns(3)
        c[0].metric(nm["abmil"], fmt(ua), "AUROC uji", delta_color="off")
        c[1].metric(nm["clam"], fmt(uc), f"{uc - ua:+.3f} vs ABMIL", delta_color="off")
        c[2].metric(nm["dense"], fmt(ud), f"{ud - ua:+.3f} vs ABMIL", delta_color="off")
        ok = True
    except Exception:
        ok = False
        st.warning("Sebagian sheet belum lengkap, ringkasan otomatis dilewati.")

    st.subheader("Jawaban tiap skenario")
    if ok:
        pd_, pm_ = None, None
        if ts is not None:
            cdl, cmn = find_col(ts, "p delong"), find_col(ts, "p mcnemar")
            pd_ = [float(x) for x in ts[cdl]] if cdl else None
            pm_ = [float(x) for x in ts[cmn]] if cmn else None
        p1 = f"DeLong p = {pd_[0]:.3f}" if pd_ else ""
        p2 = f"DeLong p = {pd_[1]:.3f}" if pd_ and len(pd_) > 1 else ""
        ans = [
            ("S1 · Agregator", f"ABMIL ({fmt(ua)}) dan CLAM ({fmt(uc)}) hampir setara pada AUROC uji; ABMIL dipakai sebagai agregator terbaik. {p1}."),
            ("S2 · Backbone", f"Swin-T unggul pada data uji (AUROC {fmt(ua)} vs {fmt(ud)}; sensitivitas {fmt(sa)} vs {fmt(sd_)}). "
                              "DenseNet201 sedikit lebih tinggi pada validasi internal, tetapi tidak bertahan di data uji."),
            ("S3 · Hyperparameter", "Swin-T relatif tahan terhadap pengaturan; konfigurasi dasar (LR 2e-4, AdamW, batch size 1) sudah mendekati terbaik. "
                                    "Learning rate besar dan SGD memberi hasil lebih buruk. Rincian ada di halaman Skenario 3."),
            ("S4 · Efisiensi", "Beban hitung per patch kedua backbone hampir sama; Swin-T lebih ringan pada inferensi MIL (waktu dan memori) "
                               "dengan parameter trainable lebih sedikit."),
            ("S5 · Signifikansi", f"Keunggulan Swin-T belum signifikan secara statistik pada 40 WSI uji ({p1}; {p2}). "
                                  "Hasil dibaca sebagai indikasi kuat, bukan bukti pasti."),
        ]
        for t, a in ans:
            with st.container(border=True):
                st.markdown(f"**{t}**  \n{a}")

    st.subheader("Training → Validasi → OOF → Uji")
    if auc is not None:
        g = auc.groupby("Model")[AUC_COLS].agg(["mean", "std"])
        fig = go.Figure()
        for m in g.index:
            fig.add_bar(name=m, x=AUC_LAB, y=[g.loc[m, (c, "mean")] for c in AUC_COLS], marker_color=mcolor(m),
                        error_y=dict(type="data", array=[g.loc[m, (c, "std")] for c in AUC_COLS], visible=True),
                        text=[f"{g.loc[m, (c, 'mean')]:.3f}" for c in AUC_COLS], textposition="inside", insidetextanchor="end", textfont=dict(color="white"))
        fig.update_layout(barmode="group", height=380, yaxis=dict(range=[0.4, 1.05]),
                          margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.12, x=0))
        st.plotly_chart(fig, width="stretch")
        gaps = auc.groupby("Model")[[c for c in ["Gap_Training_Uji", "Gap_OOF_Uji"] if c in auc.columns]].mean().round(3)
        st.markdown("**Rerata selisih AUROC**")
        st.dataframe(gaps, width="stretch")
    note("<b>Mengapa AUROC uji bisa lebih tinggi dari OOF?</b> Bukan kebocoran data. Penyebabnya: (a) model final dilatih pada seluruh 160 WSI, "
         "lebih banyak data daripada model tiap fold; (b) OOF menggabungkan probabilitas dari 5 model dengan skala berbeda sehingga AUROC gabungan cenderung lebih rendah; "
         "(c) data uji kecil (10 mutan), sehingga satu slide dapat menggeser AUROC sekitar ±0,03. Seleksi model hanya memakai validasi CV.")

    st.subheader("Keterbatasan dan saran")
    st.markdown("""
- **Data uji kecil** (40 WSI, 10 mutan) → interval kepercayaan lebar; validasi pada kohort eksternal akan memperkuat klaim.
- **Uji signifikansi memakai satu seed per model**; menambah seed atau uji berbasis seluruh seed akan lebih kokoh.
- **Ambang tetap 0,5** membuat sensitivitas dan spesifisitas berfluktuasi antar-seed; kalibrasi ambang dapat dipertimbangkan.
- **Perbandingan hyperparameter** sebaiknya melaporkan juga konfigurasi terbaik masing-masing backbone, bukan hanya konfigurasi dasar.
""")


# ------------------------------------------------------------------ main
st.sidebar.markdown('<div class="brand">🧬 TCGA-LUAD EGFR<small>Swin-T / DenseNet201 + ABMIL / CLAM-SB</small></div>', unsafe_allow_html=True)
page = st.sidebar.radio("Navigasi", PAGES, label_visibility="collapsed")
st.sidebar.caption("Hasil 5 skenario pengujian (v3)")
book = get_book()

if page == PAGES[0]:
    page_home(book)
elif page == PAGES[1]:
    page_compare(book, "S1_ringkasan", "S1_per_seed", PAGES[1], "Model utama: dua agregator MIL dengan backbone yang sama (Swin-T).")
elif page == PAGES[2]:
    page_compare(book, "S2_ringkasan", "S2_per_seed", PAGES[2], "Swin-T terbaik vs DenseNet201, keduanya memakai agregator yang sama.")
elif page == PAGES[3]:
    page_s3(book)
elif page == PAGES[4]:
    page_s4(book)
elif page == PAGES[5]:
    page_s5(book)
elif page == PAGES[6]:
    page_conclusion(book)
elif page == PAGES[7]:
    page_failed_slides()
else:
    page_prediction()
