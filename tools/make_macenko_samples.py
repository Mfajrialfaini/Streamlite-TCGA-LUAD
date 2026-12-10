"""Buat contoh patch SEBELUM/SESUDAH Macenko untuk halaman Home aplikasi Streamlit.

Layout folder Google Drive (sesuai punya Anda):
  TCGA-LUAD-WSI/
    Patches/                         patch ASLI (zip per slide, boleh di sub-folder)
    Patches_Macenko/<split>/<label>/ patch SESUDAH normalisasi (zip per slide)
    Patches_Macenko/reference/reference.png   (opsional)

Cara pakai:
  A) Google Colab (paling mudah):
       from google.colab import drive; drive.mount('/content/drive')
       !python make_macenko_samples.py --base /content/drive/MyDrive/TCGA-LUAD-WSI
     lalu unduh folder  assets/macenko_samples  dan taruh di proyek Streamlit.
  B) Komputer lokal dengan Google Drive for Desktop:
       python tools/make_macenko_samples.py --base "G:/My Drive/TCGA-LUAD-WSI"

Hanya beberapa patch yang dibaca dari tiap zip, jadi tidak perlu mengunduh seluruh dataset.
"""
import argparse, json, random, shutil, zipfile
from pathlib import Path

EXT = (".png", ".jpg", ".jpeg")


def image_names(zf):
    return sorted(n for n in zf.namelist() if n.lower().endswith(EXT) and not n.endswith("/"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="folder TCGA-LUAD-WSI (berisi Patches/ dan Patches_Macenko/)")
    ap.add_argument("--orig-dir", default=None, help="folder patch asli (default: <base>/Patches, lalu <base>/samples_orig)")
    ap.add_argument("--out", default="assets/macenko_samples")
    ap.add_argument("--n-slides", type=int, default=2, help="jumlah slide per label (Mutant/Wildtype)")
    ap.add_argument("--k", type=int, default=4, help="jumlah patch per slide")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    base, out = Path(a.base), Path(a.out)
    norm_root = base / "Patches_Macenko"
    orig_roots = [Path(a.orig_dir)] if a.orig_dir else [base / "Patches", base / "samples_orig"]

    # indeks zip patch asli: nama slide -> path (cari rekursif)
    orig = {}
    for r in orig_roots:
        if r.exists():
            for z in r.rglob("*.zip"):
                orig.setdefault(z.stem, z)
    zips = sorted(norm_root.glob("*/*/*.zip"))
    if not zips:
        raise SystemExit(f"Tidak ada zip di {norm_root}/<split>/<label>/")
    print(f"zip normalisasi: {len(zips)} · zip patch asli: {len(orig)}")

    by_label = {}
    for z in zips:
        if z.stem in orig:
            by_label.setdefault(z.parent.name, []).append(z)
    if not by_label:
        raise SystemExit("Tidak ada slide yang punya pasangan patch asli. Cek --base / --orig-dir.")

    rng = random.Random(a.seed)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for label, zs in sorted(by_label.items()):
        train = [z for z in zs if z.parent.parent.name == "train"] or zs
        for z in rng.sample(train, min(a.n_slides, len(train))):
            with zipfile.ZipFile(z) as zn, zipfile.ZipFile(orig[z.stem]) as zo:
                nn = {Path(n).stem: n for n in image_names(zn)}
                oo = {Path(n).stem: n for n in image_names(zo)}
                common = sorted(set(nn) & set(oo))
                if not common:
                    print("  lewati (nama patch tidak cocok):", z.stem)
                    continue
                kk = min(a.k, len(common))
                pick = [common[round(j * (len(common) - 1) / max(kk - 1, 1))] for j in range(kk)]
                sd = out / z.stem
                sd.mkdir(exist_ok=True)
                pairs = []
                for i, key in enumerate(pick):
                    eo, en = Path(oo[key]).suffix, Path(nn[key]).suffix
                    (sd / f"orig_{i}{eo}").write_bytes(zo.read(oo[key]))
                    (sd / f"norm_{i}{en}").write_bytes(zn.read(nn[key]))
                    pairs.append({"orig": f"{z.stem}/orig_{i}{eo}", "norm": f"{z.stem}/norm_{i}{en}", "patch": key})
                index.append({"slide": z.stem, "label": label, "split": z.parent.parent.name, "pairs": pairs})
                print("  ok:", label, z.stem[:20], f"{len(pairs)} patch")
    ref = norm_root / "reference" / "reference.png"
    if ref.exists():
        shutil.copy(ref, out / "reference.png")
    (out / "index.json").write_text(json.dumps(index, indent=2))
    print(f"Selesai: {len(index)} slide -> {out}")


if __name__ == "__main__":
    main()
