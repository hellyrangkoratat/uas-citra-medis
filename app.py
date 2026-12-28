"""
Lightbox Citra v2 - Dashboard Image Enhancement & Denoising (Topik A)
Jalankan: streamlit run app.py
"""
import base64
import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

# ====== ISI DATA DIRI KAMU DI SINI ======
NAMA = "HELLY JASON RANGKORATAT"
NIM = "24111500009"
KAMPUS = "Universitas PGRI Yogyakarta/ Prodi Teknik Biomedis"
MATKUL = "Modalitas Citra Medis"
# ========================================

st.set_page_config(page_title="Lightbox Citra", page_icon="🩻", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,800&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
html, body, .stApp, [class*="st-"] {font-family:'Plus Jakarta Sans',sans-serif;}
h1,h2,h3,.hero-title {font-family:'Fraunces',serif !important; letter-spacing:-0.01em;}
.block-container {padding-top:1.6rem; max-width:1280px;}
@keyframes rise {from {opacity:0; transform:translateY(10px);} to {opacity:1; transform:none;}}
.hero {background:linear-gradient(120deg,#1E1B3A 0%,#5B3FD9 62%,#2EC4A6 120%); color:#fff;
  border-radius:18px; padding:26px 30px; margin-bottom:1.2rem; animation:rise .6s ease both;
  box-shadow:0 10px 30px rgba(91,63,217,.25);}
.hero-title {font-size:2.7rem; font-weight:800; line-height:1.05; margin:0;}
.hero-sub {margin:8px 0 14px 0; color:#E4DEFF; font-size:1.02rem;}
.pill {display:inline-block; padding:4px 12px; margin:0 6px 4px 0; border-radius:99px; font-size:.8rem;
  font-weight:600; background:rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.3);}
.chip {display:inline-block; padding:5px 13px; margin:0 8px 8px 0; border-radius:99px; font-size:.85rem;
  font-weight:600; color:#1E1B3A; background:#FFE3DD; border:1px solid #FF6B57;}
.chip.ok {background:#D9F5EE; border-color:#2EC4A6;}
[data-testid="stImage"] img {background:#12102A; padding:12px; border-radius:14px;
  box-shadow:0 6px 18px rgba(30,27,58,.18); transition:box-shadow .25s;}
[data-testid="stImage"] img:hover {box-shadow:0 10px 28px rgba(91,63,217,.35);}
[data-testid="stMetric"] {background:#fff; border-left:5px solid #5B3FD9; padding:12px 16px; border-radius:12px;
  box-shadow:0 3px 12px rgba(30,27,58,.08); transition:transform .2s, box-shadow .2s; animation:rise .5s ease both;}
[data-testid="stMetric"]:hover {transform:translateY(-4px); box-shadow:0 10px 22px rgba(91,63,217,.22);}
button[data-baseweb="tab"] {font-weight:600;}
.card {background:#fff; border-radius:14px; padding:18px 20px; box-shadow:0 3px 12px rgba(30,27,58,.08);
  border-top:5px solid #FF6B57; margin-bottom:12px;}
.card small {color:#6A6590; letter-spacing:.08em; text-transform:uppercase; font-weight:700;}
.card p {margin:4px 0 0 0; font-size:1.1rem; font-weight:600;}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- state
DEFAULTS = dict(bright=0, contrast=1.0, gamma=1.0, he="Tidak ada", clip=2.0, tile=8,
                filters=[], g_k=5, g_s=1.0, m_k=3, b_d=7, b_sc=50, b_ss=50)
PRESETS = {
    "Manual": {},
    "X-Ray kontras rendah": dict(contrast=1.3, he="CLAHE", clip=3.0, filters=["Gaussian"], g_k=3, g_s=0.8),
    "Citra berderau (noisy)": dict(filters=["Median", "Bilateral"], m_k=5, b_d=9, b_sc=75, b_ss=75),
    "CT terlalu gelap": dict(bright=40, gamma=1.6, he="Global (HE)"),
}
COLORMAPS = {"Grayscale": None, "Bone": cv2.COLORMAP_BONE, "Inferno": cv2.COLORMAP_INFERNO,
             "Viridis": cv2.COLORMAP_VIRIDIS, "Jet": cv2.COLORMAP_JET}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("preset", "Manual")
st.session_state.setdefault("cmap", "Grayscale")

def apply_preset():
    st.session_state.update({**DEFAULTS, **PRESETS[st.session_state["preset"]]})
    st.toast(f"Preset aktif: {st.session_state['preset']}", icon="✨")

def apply_suggestion(name):
    st.session_state["preset"] = name
    apply_preset()

def reset_all():
    st.session_state.update(DEFAULTS)
    st.session_state["preset"] = "Manual"
    st.toast("Semua parameter dikembalikan", icon="↩️")

# ---------------------------------------------------------------- utilitas gambar
def make_phantom():
    """Citra sintetis mirip rontgen dada (kontras rendah + noise) untuk demo."""
    rng = np.random.default_rng(7)
    img = np.full((420, 420), 70, np.uint8)
    cv2.ellipse(img, (210, 215), (160, 190), 0, 0, 360, 105, -1)
    cv2.ellipse(img, (150, 210), (55, 110), 0, 0, 360, 62, -1)
    cv2.ellipse(img, (270, 210), (55, 110), 0, 0, 360, 62, -1)
    cv2.line(img, (210, 60), (210, 380), 135, 14)
    for y in range(90, 340, 38):
        cv2.ellipse(img, (210, y), (140, 18), 0, 200, 340, 120, 3)
    noisy = img.astype(np.float32) + rng.normal(0, 14, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)

def load_gray(file):
    arr = np.array(Image.open(file).convert("RGB"))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

def entropy(g):
    h = cv2.calcHist([g], [0], None, [256], [0, 256]).ravel()
    p = h / h.sum(); p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

def view(img, cmap):
    """Ubah citra grayscale menjadi RGB untuk ditampilkan (opsional pseudo-color)."""
    code = COLORMAPS[cmap]
    if code is None:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(cv2.applyColorMap(img, code), cv2.COLOR_BGR2RGB)

def show(img, caption=None):
    try:
        st.image(img, caption=caption, width="stretch", clamp=True)
    except Exception:
        st.image(img, caption=caption, use_container_width=True, clamp=True)

def run_pipeline(gray, s):
    """Mengembalikan daftar tahap: (nama, citra, keterangan). Tahap terakhir = hasil akhir."""
    steps = [("Asli", gray, "Citra masukan (grayscale).")]
    img = gray
    if s["bright"] != 0 or s["contrast"] != 1.0:
        img = cv2.convertScaleAbs(img, alpha=s["contrast"], beta=s["bright"])
        steps.append(("Kecerahan dan kontras", img, f"alpha (kontras) = {s['contrast']}, beta (kecerahan) = {s['bright']}"))
    if s["gamma"] != 1.0:
        lut = np.array([255 * (i / 255) ** (1 / s["gamma"]) for i in range(256)], np.uint8)
        img = cv2.LUT(img, lut)
        steps.append(("Gamma", img, f"gamma = {s['gamma']}"))
    if s["he"] == "Global (HE)":
        img = cv2.equalizeHist(img)
        steps.append(("Histogram Equalization", img, "Pemerataan histogram global."))
    elif s["he"] == "CLAHE":
        img = cv2.createCLAHE(clipLimit=s["clip"], tileGridSize=(s["tile"], s["tile"])).apply(img)
        steps.append(("CLAHE", img, f"clip limit = {s['clip']}, tile = {s['tile']} x {s['tile']}"))
    if "Gaussian" in s["filters"]:
        img = cv2.GaussianBlur(img, (s["g_k"], s["g_k"]), s["g_s"])
        steps.append(("Filter Gaussian", img, f"kernel = {s['g_k']}, sigma = {s['g_s']}"))
    if "Median" in s["filters"]:
        img = cv2.medianBlur(img, s["m_k"])
        steps.append(("Filter Median", img, f"kernel = {s['m_k']}"))
    if "Bilateral" in s["filters"]:
        img = cv2.bilateralFilter(img, s["b_d"], s["b_sc"], s["b_ss"])
        steps.append(("Filter Bilateral", img, f"diameter = {s['b_d']}, sigma warna = {s['b_sc']}, sigma ruang = {s['b_ss']}"))
    return steps

def diagnose(g):
    """Membaca kondisi citra dan menyarankan preset."""
    mean, std = float(g.mean()), float(g.std())
    noise = float(np.std(g.astype(np.float32) - cv2.medianBlur(g, 3).astype(np.float32)))
    tips = []
    if mean < 90: tips.append("Citra cenderung gelap")
    elif mean > 170: tips.append("Citra cenderung terlalu terang")
    if std < 45: tips.append("Kontras rendah")
    if noise > 6: tips.append("Noise cukup tinggi")
    suggest = None
    if noise > 6: suggest = "Citra berderau (noisy)"
    elif std < 45: suggest = "X-Ray kontras rendah"
    elif mean < 90: suggest = "CT terlalu gelap"
    return tips, suggest

def hist_figure(before, after, log):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), sharey=True)
    fig.patch.set_facecolor("#12102A")
    for ax, g, title, c in [(axes[0], before, "Histogram asli", "#A99BF5"),
                            (axes[1], after, "Histogram hasil", "#FF8A6B")]:
        h = cv2.calcHist([g], [0], None, [256], [0, 256]).ravel()
        ax.set_facecolor("#12102A")
        ax.fill_between(range(256), h, color=c, alpha=.9, linewidth=0)
        ax.set_title(title, color="#EDE9FF", fontsize=11, loc="left")
        ax.set_xlim(0, 255)
        if log: ax.set_yscale("log")
        ax.set_xlabel("Intensitas piksel (0-255)", color="#B5AFE0", fontsize=9)
        ax.tick_params(colors="#B5AFE0", labelsize=8)
        for sp in ax.spines.values(): sp.set_color("#35316A")
    axes[0].set_ylabel("Jumlah piksel", color="#B5AFE0", fontsize=9)
    fig.tight_layout()
    return fig

def _b64(img, maxw=720):
    h, w = img.shape[:2]
    if w > maxw:
        img = cv2.resize(img, (maxw, int(h * maxw / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf).decode(), img.shape[1], img.shape[0]

COMPARER = """
<style>
body{margin:0;font-family:Arial,sans-serif}
.w{position:relative;width:100%;max-width:__W__px;margin:0 auto;background:#12102A;border-radius:14px;
overflow:hidden;user-select:none;touch-action:none;cursor:ew-resize;box-shadow:0 6px 18px rgba(30,27,58,.25)}
.w img{display:block;width:100%;pointer-events:none}
.t{position:absolute;inset:0;clip-path:inset(0 50% 0 0)}
.l{position:absolute;top:0;bottom:0;left:50%;width:3px;background:#FF6B57;transform:translateX(-50%)}
.k{position:absolute;top:50%;left:50%;width:40px;height:40px;border-radius:50%;background:#FF6B57;color:#fff;
transform:translate(-50%,-50%);display:flex;align-items:center;justify-content:center;font-size:18px;
font-weight:700;box-shadow:0 2px 10px rgba(0,0,0,.45)}
.g{position:absolute;top:12px;padding:3px 11px;background:rgba(18,16,42,.78);color:#fff;font-size:12px;
border-radius:99px;letter-spacing:.08em;font-weight:700}
</style>
<div class="w" id="w">
<img src="data:image/png;base64,__B__">
<div class="t" id="t"><img src="data:image/png;base64,__A__"></div>
<div class="l" id="l"></div><div class="k" id="k">&#8596;</div>
<span class="g" style="left:12px">ASLI</span><span class="g" style="right:12px">HASIL</span>
</div>
<script>
const w=document.getElementById('w'),t=document.getElementById('t'),l=document.getElementById('l'),k=document.getElementById('k');
let d=false;
function set(e){const b=w.getBoundingClientRect();let v=(e.clientX-b.left)/b.width*100;v=Math.max(0,Math.min(100,v));
t.style.clipPath='inset(0 '+(100-v)+'% 0 0)';l.style.left=v+'%';k.style.left=v+'%';}
w.addEventListener('pointerdown',e=>{d=true;set(e)});
window.addEventListener('pointermove',e=>{if(d)set(e)});
window.addEventListener('pointerup',()=>{d=false});
</script>
"""

def comparer(a, b):
    ea, w, h = _b64(a)
    eb, _, _ = _b64(b)
    html = COMPARER.replace("__A__", ea).replace("__B__", eb).replace("__W__", str(w))
    if hasattr(st, "iframe"):
        st.iframe(html, height=h + 12)
    else:
        components.html(html, height=h + 12)

# ---------------------------------------------------------------- header + navigasi
st.markdown(f"""<div class="hero"><p class="hero-title">Lightbox Citra</p>
<p class="hero-sub">Perbaiki kontras dan kurangi noise pada citra X-Ray, CT, dan MRI, lalu bandingkan hasilnya secara langsung.</p>
<span class="pill">Topik A: Enhancement dan Denoising</span><span class="pill">{MATKUL}</span><span class="pill">{NAMA} | {NIM}</span></div>""",
            unsafe_allow_html=True)

page = st.sidebar.radio("Menu", ["🔬 Enhancement Lab", "📘 Panduan Fitur", "👤 About Me"])

# ---------------------------------------------------------------- halaman utama
if page.endswith("Enhancement Lab"):
    sb = st.sidebar
    sb.divider()
    file = sb.file_uploader("Unggah citra medis", type=["jpg", "jpeg", "png"])
    sb.selectbox("Preset cepat", list(PRESETS), key="preset", on_change=apply_preset)
    sb.button("Reset semua parameter", on_click=reset_all)

    with sb.expander("1. Kecerahan dan kontras", expanded=True):
        st.slider("Kecerahan (beta)", -100, 100, key="bright")
        st.slider("Kontras (alpha)", 0.5, 3.0, step=0.05, key="contrast")
        st.slider("Gamma", 0.3, 3.0, step=0.05, key="gamma")
    with sb.expander("2. Histogram equalization", expanded=True):
        st.selectbox("Metode", ["Tidak ada", "Global (HE)", "CLAHE"], key="he")
        if st.session_state["he"] == "CLAHE":
            st.slider("Clip limit", 1.0, 10.0, step=0.5, key="clip")
            st.slider("Tile grid", 2, 16, key="tile")
    with sb.expander("3. Filter penghalus", expanded=True):
        st.multiselect("Aktifkan filter (diterapkan berurutan)", ["Gaussian", "Median", "Bilateral"], key="filters")
        f = st.session_state["filters"]
        if "Gaussian" in f:
            st.slider("Gaussian: ukuran kernel", 3, 21, step=2, key="g_k")
            st.slider("Gaussian: sigma", 0.1, 5.0, step=0.1, key="g_s")
        if "Median" in f:
            st.slider("Median: ukuran kernel", 3, 21, step=2, key="m_k")
        if "Bilateral" in f:
            st.slider("Bilateral: diameter", 3, 15, key="b_d")
            st.slider("Bilateral: sigma warna", 10, 200, key="b_sc")
            st.slider("Bilateral: sigma ruang", 10, 200, key="b_ss")
    with sb.expander("4. Tampilan warna"):
        st.selectbox("Pseudo-color (hanya tampilan)", list(COLORMAPS), key="cmap")

    if file is not None:
        gray = load_gray(file)
        st.caption(f"Berkas: {file.name} ({gray.shape[1]} x {gray.shape[0]} px, dikonversi ke grayscale)")
    else:
        gray = make_phantom()
        st.info("Belum ada citra yang diunggah, jadi ini citra contoh sintetis (mirip X-Ray dada dengan noise). "
                "Unggah JPG, JPEG, atau PNG di sidebar untuk memakai citra sendiri.")

    # diagnosis cepat
    tips, suggest = diagnose(gray)
    chips = "".join(f'<span class="chip">{t}</span>' for t in tips) or '<span class="chip ok">Kondisi citra tampak baik</span>'
    st.markdown(f"**Diagnosis cepat**<br>{chips}", unsafe_allow_html=True)
    if suggest and st.session_state["preset"] != suggest:
        st.button(f"✨ Terapkan saran: {suggest}", on_click=apply_suggestion, args=(suggest,))

    steps = run_pipeline(gray, st.session_state)
    result = steps[-1][1]
    cmap = st.session_state["cmap"]
    v_orig, v_res = view(gray, cmap), view(result, cmap)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rata-rata intensitas", f"{result.mean():.1f}", f"{result.mean() - gray.mean():+.1f}")
    m2.metric("Kontras (std)", f"{result.std():.1f}", f"{result.std() - gray.std():+.1f}")
    m3.metric("Entropi", f"{entropy(result):.2f}", f"{entropy(result) - entropy(gray):+.2f}")
    psnr = cv2.PSNR(gray, result)
    m4.metric("PSNR vs asli", "tak terhingga" if np.isinf(psnr) else f"{psnr:.1f} dB")

    t1, t2, t3, t4, t5 = st.tabs(["Berdampingan", "Geser bandingkan", "Peta perubahan", "Lup detail", "Jejak proses"])

    with t1:
        c1, c2 = st.columns(2)
        c1.subheader("Citra asli")
        with c1: show(v_orig)
        c2.subheader("Citra hasil")
        with c2: show(v_res)

    with t2:
        st.caption("Tekan dan geser pada gambar untuk membandingkan citra asli (kiri) dengan hasil (kanan).")
        comparer(v_orig, v_res)

    with t3:
        diff = cv2.absdiff(gray, result)
        dn = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX) if diff.max() > 0 else diff
        heat = cv2.cvtColor(cv2.applyColorMap(dn, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        a, b = st.columns([3, 2])
        with a: show(heat, "Semakin terang berarti semakin besar perubahan piksel")
        b.metric("Rata-rata selisih piksel", f"{diff.mean():.2f}")
        b.metric("Selisih maksimum", f"{int(diff.max())}")
        b.caption("Area terang menunjukkan bagian citra yang paling banyak berubah oleh pemrosesan.")

    with t4:
        z1, z2, z3 = st.columns(3)
        zoom = z1.slider("Zoom", 2, 8, 4)
        zx = z2.slider("Posisi horizontal (%)", 0, 100, 50)
        zy = z3.slider("Posisi vertikal (%)", 0, 100, 50)
        H, W = gray.shape
        cw, ch = max(8, W // zoom), max(8, H // zoom)
        x0, y0 = int((W - cw) * zx / 100), int((H - ch) * zy / 100)
        overview = v_orig.copy()
        cv2.rectangle(overview, (x0, y0), (x0 + cw, y0 + ch), (255, 107, 87), max(2, W // 150))
        up = max(1, 400 // cw)
        crop = lambda im: cv2.resize(im[y0:y0 + ch, x0:x0 + cw], None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST)
        k1, k2, k3 = st.columns(3)
        with k1: show(overview, "Lokasi area")
        with k2: show(crop(v_orig), "Asli (diperbesar)")
        with k3: show(crop(v_res), "Hasil (diperbesar)")

    with t5:
        if len(steps) == 1:
            st.info("Belum ada tahap aktif. Geser slider atau pilih preset di sidebar.")
        else:
            names = [s[0] for s in steps[1:]]
            pick = st.select_slider("Pilih tahap pemrosesan", options=names, value=names[-1])
            i = names.index(pick) + 1
            p1, p2 = st.columns(2)
            p1.markdown(f"**Sebelum:** {steps[i - 1][0]}")
            p2.markdown(f"**Sesudah:** {steps[i][0]}")
            with p1: show(view(steps[i - 1][1], cmap))
            with p2: show(view(steps[i][1], cmap), steps[i][2])

    st.subheader("Analisis histogram")
    logscale = st.toggle("Skala logaritmik (memperjelas bagian yang kecil)")
    fig = hist_figure(gray, result, logscale)
    st.pyplot(fig)
    plt.close(fig)

    ok, buf = cv2.imencode(".png", result)
    if ok:
        st.download_button("⬇️ Unduh citra hasil (PNG)", buf.tobytes(), "hasil_enhancement.png", "image/png")

elif page.endswith("Panduan Fitur"):
    st.header("Panduan fitur")
    st.caption("Urutan pemrosesan: kecerahan/kontras, gamma, histogram equalization, lalu filter penghalus. Klik tiap kartu untuk membaca penjelasannya.")
    topik = [
        ("Kecerahan dan kontras", "Setiap piksel diubah dengan rumus **hasil = alpha x piksel + beta**. Alpha mengatur kontras, beta mengatur kecerahan."),
        ("Gamma", "Pencerahan non-linear. Nilai di atas 1 mengangkat area gelap tanpa membuat area terang menjadi jebol."),
        ("Histogram Equalization (HE)", "Meratakan sebaran intensitas secara global sehingga citra pucat menjadi lebih kontras. Kekurangannya: noise ikut menguat."),
        ("CLAHE", "HE yang dikerjakan per blok kecil dengan batas penguatan (clip limit). Lebih aman untuk citra bernoise dan menjaga detail lokal."),
        ("Filter Gaussian", "Rata-rata berbobot berbentuk lonceng. Sigma yang besar membuat citra makin halus sekaligus makin buram."),
        ("Filter Median", "Mengganti piksel dengan nilai tengah tetangganya. Sangat baik untuk noise bintik dan tepi tetap tajam."),
        ("Filter Bilateral", "Menghaluskan hanya antar piksel yang intensitasnya mirip, sehingga tepi organ atau tulang tetap tegas."),
        ("Statistik: entropi dan PSNR", "Entropi menggambarkan kekayaan informasi intensitas. PSNR menunjukkan seberapa jauh hasil berbeda dari citra asli."),
    ]
    for judul, isi in topik:
        with st.expander(judul):
            st.markdown(isi)
    st.markdown("**Fitur interaktif:** diagnosis cepat dan saran preset, pseudo-color, geser bandingkan, peta perubahan, lup detail, dan jejak proses.")
    st.warning("Aplikasi ini untuk tujuan pembelajaran, bukan alat diagnosis klinis.")

else:
    st.header("About Me")
    a, b, c = st.columns(3)
    a.markdown(f'<div class="card"><small>Nama</small><p>{NAMA}</p></div><div class="card"><small>NIM</small><p>{NIM}</p></div>', unsafe_allow_html=True)
    b.markdown(f'<div class="card"><small>Institusi</small><p>{KAMPUS}</p></div><div class="card"><small>Mata kuliah</small><p>{MATKUL}</p></div>', unsafe_allow_html=True)
    c.markdown('<div class="card"><small>Proyek</small><p>Dashboard Interaktif Analisis Citra Medis, Topik A: Image Enhancement dan Denoising</p></div>'
               '<div class="card"><small>Teknologi</small><p>Python, Streamlit, OpenCV, NumPy, Matplotlib</p></div>', unsafe_allow_html=True)
