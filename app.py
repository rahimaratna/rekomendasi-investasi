"""
=============================================================================
  SPK Pemilihan Instrumen Investasi Aman untuk Generasi Z
  Metode: ROC (Rank Order Centroid) + TOPSIS
  Author  : [Nama Anda]
  Framework: Streamlit
=============================================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
from io import StringIO

# ─────────────────────────────────────────────────────────────────────────────
# 0.  KONFIGURASI HALAMAN & CUSTOM CSS
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="InvestSmart SPK",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500;600&display=swap');

/* ── Global Reset & Variables ── */
:root {
    --bg-primary:   #0d1117;
    --bg-card:      #161b22;
    --bg-card2:     #1c2333;
    --accent-gold:  #f0b429;
    --accent-teal:  #38bdf8;
    --accent-green: #34d399;
    --accent-red:   #f87171;
    --text-main:    #e6edf3;
    --text-muted:   #7d8590;
    --border:       #30363d;
    --radius:       14px;
    --shadow:       0 8px 32px rgba(0,0,0,0.45);
}

html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--bg-primary) !important;
    color: var(--text-main) !important;
    font-family: 'DM Sans', sans-serif;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: var(--bg-card) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text-main) !important; }

/* Headings */
h1, h2, h3 { font-family: 'DM Serif Display', serif !important; }

/* ── Page header banner ── */
.page-header {
    background: linear-gradient(135deg, #1a2540 0%, #0d1117 60%, #1a2034 100%);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 28px 36px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}
.page-header::before {
    content: '';
    position: absolute;
    top: -40px; right: -40px;
    width: 200px; height: 200px;
    background: radial-gradient(circle, rgba(240,180,41,0.12) 0%, transparent 70%);
    border-radius: 50%;
}
.page-header h1 { color: var(--accent-gold) !important; margin: 0 0 4px; font-size: 1.9rem; }
.page-header p  { color: var(--text-muted); margin: 0; font-size: 0.92rem; }

/* ── Recommendation Cards ── */
.rec-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 22px 24px;
    height: 100%;
    position: relative;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.rec-card:hover {
    transform: translateY(-4px);
    box-shadow: var(--shadow);
}
.rec-card.rank-1 { border-top: 3px solid var(--accent-gold); }
.rec-card.rank-2 { border-top: 3px solid var(--text-muted); }
.rec-card.rank-3 { border-top: 3px solid #cd7f32; }

.rank-badge {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 3px 10px;
    border-radius: 20px;
    margin-bottom: 10px;
}
.rank-1 .rank-badge { background: rgba(240,180,41,0.15); color: var(--accent-gold); }
.rank-2 .rank-badge { background: rgba(125,133,144,0.15); color: var(--text-muted); }
.rank-3 .rank-badge { background: rgba(205,127,50,0.15); color: #cd7f32; }

.card-name  { font-family: 'DM Serif Display', serif; font-size: 1.22rem; color: var(--text-main); margin: 0 0 4px; }
.card-type  { font-size: 0.82rem; color: var(--text-muted); margin: 0 0 16px; }

.metric-row { display: flex; gap: 14px; flex-wrap: wrap; margin-bottom: 12px; }
.metric-chip {
    background: var(--bg-card2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 14px;
    text-align: center;
    flex: 1;
    min-width: 80px;
}
.metric-chip .m-label { font-size: 0.72rem; color: var(--text-muted); display: block; }
.metric-chip .m-value { font-size: 1.05rem; font-weight: 600; }
.m-green { color: var(--accent-green); }
.m-red   { color: var(--accent-red); }
.m-blue  { color: var(--accent-teal); }
.m-gold  { color: var(--accent-gold); }

.score-bar-wrap { margin-top: 14px; }
.score-bar-label { display: flex; justify-content: space-between; font-size: 0.78rem; color: var(--text-muted); margin-bottom: 4px; }
.score-bar-bg   { background: var(--bg-card2); border-radius: 4px; height: 7px; overflow: hidden; }
.score-bar-fill {
    height: 100%;
    border-radius: 4px;
    background: linear-gradient(90deg, var(--accent-teal), var(--accent-green));
}

/* ── Section labels ── */
.section-label {
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 14px;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--border);
}

/* ── Info box ── */
.info-box {
    background: rgba(56,189,248,0.08);
    border: 1px solid rgba(56,189,248,0.25);
    border-radius: var(--radius);
    padding: 14px 18px;
    font-size: 0.88rem;
    color: var(--accent-teal);
    margin-bottom: 18px;
}

/* ── Algorithm step cards ── */
.algo-step {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent-gold);
    border-radius: var(--radius);
    padding: 16px 20px;
    margin-bottom: 16px;
}
.algo-step h4 { color: var(--accent-gold); margin: 0 0 8px; font-size: 0.95rem; }

/* ── DataFrames ── */
[data-testid="stDataFrame"] table { font-size: 0.83rem !important; }
[data-testid="stDataFrame"] thead th {
    background: var(--bg-card2) !important;
    color: var(--text-muted) !important;
    font-weight: 600 !important;
    letter-spacing: 0.04em;
}

/* ── Inputs ── */
[data-testid="stSlider"] *, [data-testid="stSelectbox"] *, [data-testid="stNumberInput"] * {
    color: var(--text-main) !important;
}

/* ── Sidebar nav button ── */
.nav-btn {
    display: block;
    width: 100%;
    padding: 10px 14px;
    border-radius: 8px;
    border: none;
    background: transparent;
    color: var(--text-muted);
    font-size: 0.9rem;
    text-align: left;
    cursor: pointer;
    margin-bottom: 4px;
    transition: background 0.15s;
}
.nav-btn:hover { background: rgba(255,255,255,0.06); }
.nav-btn.active { background: rgba(240,180,41,0.12); color: var(--accent-gold); font-weight: 600; }

/* ── Footer ── */
.footer {
    margin-top: 48px;
    padding-top: 18px;
    border-top: 1px solid var(--border);
    font-size: 0.78rem;
    color: var(--text-muted);
    text-align: center;
}

/* Streamlit element color fixes */
.stMarkdown p { color: var(--text-main) !important; }
.stAlert       { border-radius: var(--radius) !important; }
label          { color: var(--text-muted) !important; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  DATA MASTER (DUMMY — ganti dengan baca CSV di produksi)
# ─────────────────────────────────────────────────────────────────────────────

CRITERIA_INFO = {
    "K1": {"name": "Tingkat Risiko",            "type": "cost",    "unit": "skala 1-5"},
    "K2": {"name": "Minimal Modal",             "type": "cost",    "unit": "Rp"},
    "K3": {"name": "Return 1 Tahun",            "type": "benefit", "unit": "%"},
    "K4": {"name": "Likuiditas",                "type": "benefit", "unit": "skala 1-5"},
    "K5": {"name": "Biaya Transaksi/Pajak",     "type": "cost",    "unit": "%"},
    "K6": {"name": "Fleksibilitas Pembayaran",  "type": "benefit", "unit": "skala 1-5"},
}

DUMMY_CSV = """Nama Produk,Jenis Aset,K1,K2,K3,K4,K5,K6
Sucorinvest Money Market Fund,Reksa Dana Pasar Uang,1,10000,4.85,4,0.0,5
Trimegah Dana Tetap Syariah,Reksa Dana Pendapatan Tetap,2,10000,7.20,4,0.0,5
Saham BBCA,Saham Blue Chip,4,476000,18.50,5,0.1,4
Saham BBRI,Saham Blue Chip,4,387500,12.30,5,0.1,4
ORI024,Obligasi Ritel Negara,2,1000000,6.40,2,0.0,3
SBR013,Savings Bond Ritel,2,1000000,6.75,2,0.0,3
Emas Pegadaian (Tabungan),Emas,3,10000,11.20,3,0.5,4
Deposito BCA (3 bln),Deposito Bank,1,8000000,3.75,3,0.0,2
Reksa Dana Saham Mirae,Reksa Dana Saham,4,10000,22.10,4,0.0,5
P2P Lending Modalku,P2P Lending,5,250000,14.00,3,0.0,3
"""

CSV_COLUMNS = ["Nama Produk", "Jenis Aset", "K1", "K2", "K3", "K4", "K5", "K6"]

def load_default_data() -> pd.DataFrame:
    """Load dummy data from inline CSV string."""
    df = pd.read_csv(StringIO(DUMMY_CSV))
    df["K2"] = df["K2"].astype(float)
    return df

def load_csv_file(path: str) -> pd.DataFrame:
    """Load data from external CSV (dipakai saat sudah ada file asli)."""
    df = pd.read_csv(path)
    df["K2"] = df["K2"].astype(float)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2.  ALGORITMA : ROC (Rank Order Centroid)
# ─────────────────────────────────────────────────────────────────────────────

def compute_roc_weights(ranking: dict[str, int]) -> dict[str, float]:
    """
    Hitung bobot ROC dari kamus {kriteria: rank}.
    Rank 1 = prioritas TERTINGGI.

    Formula ROC:
        w_j = (1/n) * Σ_{k=j}^{n} (1/k)
    
    di mana j adalah urutan kepentingan (1 = terpenting).
    """
    n = len(ranking)
    # Urutkan kriteria dari rank 1 → n
    sorted_criteria = sorted(ranking.items(), key=lambda x: x[1])

    weights = {}
    for idx, (criterion, _) in enumerate(sorted_criteria):
        j = idx + 1                        # posisi (1-based)
        w = (1 / n) * sum(1 / k for k in range(j, n + 1))
        weights[criterion] = w

    # Normalisasi (jumlah = 1, sudah terpenuhi secara teoritis, tapi pastikan)
    total = sum(weights.values())
    weights = {k: v / total for k, v in weights.items()}
    return weights


# ─────────────────────────────────────────────────────────────────────────────
# 3.  ALGORITMA : TOPSIS
# ─────────────────────────────────────────────────────────────────────────────

def compute_topsis(
    df: pd.DataFrame,
    weights: dict[str, float],
    criteria_info: dict,
) -> pd.DataFrame:
    """
    Jalankan TOPSIS dan kembalikan DataFrame hasil dengan kolom tambahan:
    skor TOPSIS (C*) dan ranking.

    Returns dict berisi tabel antara (untuk Halaman Transparansi) dan
    DataFrame hasil akhir.
    """
    criteria_keys = list(criteria_info.keys())  # ["K1","K2","K3","K4","K5","K6"]
    matrix = df[criteria_keys].values.astype(float)
    m, n = matrix.shape

    # ── Step 1 : Matriks Keputusan (sudah ada) ──────────────────────────────

    # ── Step 2 : Normalisasi (Vector Normalization) ──────────────────────────
    col_norms = np.sqrt((matrix ** 2).sum(axis=0))
    col_norms[col_norms == 0] = 1e-10            # hindari div-by-zero
    norm_matrix = matrix / col_norms

    # ── Step 3 : Matriks Ternormalisasi Terbobot ─────────────────────────────
    weight_vector = np.array([weights[k] for k in criteria_keys])
    weighted_matrix = norm_matrix * weight_vector

    # ── Step 4 : Ideal Positif (A+) & Ideal Negatif (A-) ────────────────────
    a_plus  = np.zeros(n)
    a_minus = np.zeros(n)

    for j, k in enumerate(criteria_keys):
        col = weighted_matrix[:, j]
        if criteria_info[k]["type"] == "benefit":
            a_plus[j]  = col.max()
            a_minus[j] = col.min()
        else:  # cost
            a_plus[j]  = col.min()
            a_minus[j] = col.max()

    # ── Step 5 : Jarak ke Ideal ──────────────────────────────────────────────
    d_plus  = np.sqrt(((weighted_matrix - a_plus) ** 2).sum(axis=1))
    d_minus = np.sqrt(((weighted_matrix - a_minus) ** 2).sum(axis=1))

    # ── Step 6 : Nilai Preferensi (C*) ──────────────────────────────────────
    denom = d_plus + d_minus
    denom[denom == 0] = 1e-10
    c_star = d_minus / denom

    # ── Susun hasil ──────────────────────────────────────────────────────────
    result_df = df.copy().reset_index(drop=True)
    result_df["D+"]      = d_plus.round(6)
    result_df["D-"]      = d_minus.round(6)
    result_df["Skor C*"] = c_star.round(6)
    result_df["Ranking"] = result_df["Skor C*"].rank(ascending=False).astype(int)
    result_df.sort_values("Ranking", inplace=True)
    result_df.reset_index(drop=True, inplace=True)

    # ── Kemas tabel antara untuk transparansi ────────────────────────────────
    norm_df = pd.DataFrame(
        norm_matrix,
        columns=criteria_keys,
        index=df["Nama Produk"].values,
    ).round(6)

    weighted_df = pd.DataFrame(
        weighted_matrix,
        columns=criteria_keys,
        index=df["Nama Produk"].values,
    ).round(6)

    ideal_df = pd.DataFrame(
        {"A+ (Ideal Positif)": a_plus, "A- (Ideal Negatif)": a_minus},
        index=criteria_keys,
    ).round(6)

    steps = {
        "norm_matrix":     norm_df,
        "weighted_matrix": weighted_df,
        "ideal":           ideal_df,
    }

    return result_df, steps


# ─────────────────────────────────────────────────────────────────────────────
# 4.  SESSION STATE
# ─────────────────────────────────────────────────────────────────────────────

def init_session_state():
    if "data" not in st.session_state:
        st.session_state.data = load_default_data()
    if "page" not in st.session_state:
        st.session_state.page = "Dashboard"


# ─────────────────────────────────────────────────────────────────────────────
# 5.  KOMPONEN UI REUSABLE
# ─────────────────────────────────────────────────────────────────────────────

def render_page_header(title: str, subtitle: str):
    st.markdown(
        f"""
        <div class="page-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_label(text: str):
    st.markdown(f'<p class="section-label">{text}</p>', unsafe_allow_html=True)


def render_info_box(text: str):
    st.markdown(f'<div class="info-box">ℹ️ &nbsp;{text}</div>', unsafe_allow_html=True)


def risk_label(val: float) -> str:
    levels = {1: "Sangat Rendah", 2: "Rendah", 3: "Sedang", 4: "Tinggi", 5: "Sangat Tinggi"}
    return levels.get(int(round(val)), str(val))


def liquidity_label(val: float) -> str:
    levels = {1: "Sangat Lambat", 2: "Lambat", 3: "Sedang", 4: "Cepat", 5: "Instan"}
    return levels.get(int(round(val)), str(val))


def render_recommendation_card(rank: int, row: pd.Series, max_score: float):
    rank_class = {1: "rank-1", 2: "rank-2", 3: "rank-3"}.get(rank, "rank-3")
    medal = {1: "🥇 #1 Terbaik", 2: "🥈 #2 Runner Up", 3: "🥉 #3 Alternatif"}.get(rank, f"#{rank}")
    bar_pct = (row["Skor C*"] / max_score * 100) if max_score > 0 else 0

    risk_color = "m-green" if row["K1"] <= 2 else ("m-gold" if row["K1"] == 3 else "m-red")
    return_color = "m-green" if row["K3"] >= 8 else ("m-gold" if row["K3"] >= 4 else "m-blue")

    st.markdown(
        f"""
        <div class="rec-card {rank_class}">
            <span class="rank-badge">{medal}</span>
            <p class="card-name">{row['Nama Produk']}</p>
            <p class="card-type">{row['Jenis Aset']}</p>
            <div class="metric-row">
                <div class="metric-chip">
                    <span class="m-label">Return 1 Thn</span>
                    <span class="m-value {return_color}">{row['K3']:.2f}%</span>
                </div>
                <div class="metric-chip">
                    <span class="m-label">Risiko</span>
                    <span class="m-value {risk_color}">{risk_label(row['K1'])}</span>
                </div>
                <div class="metric-chip">
                    <span class="m-label">Likuiditas</span>
                    <span class="m-value m-blue">{liquidity_label(row['K4'])}</span>
                </div>
            </div>
            <div class="metric-row">
                <div class="metric-chip">
                    <span class="m-label">Modal Min.</span>
                    <span class="m-value m-gold">Rp {row['K2']:,.0f}</span>
                </div>
                <div class="metric-chip">
                    <span class="m-label">Biaya/Pajak</span>
                    <span class="m-value">{row['K5']:.2f}%</span>
                </div>
                <div class="metric-chip">
                    <span class="m-label">Skor TOPSIS</span>
                    <span class="m-value m-blue">{row['Skor C*']:.4f}</span>
                </div>
            </div>
            <div class="score-bar-wrap">
                <div class="score-bar-label">
                    <span>Skor Preferensi</span>
                    <span>{bar_pct:.1f}%</span>
                </div>
                <div class="score-bar-bg">
                    <div class="score-bar-fill" style="width:{bar_pct:.1f}%"></div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 6.  HALAMAN 1 — DASHBOARD REKOMENDASI
# ─────────────────────────────────────────────────────────────────────────────

def page_dashboard():
    render_page_header(
        "📈 Dashboard Rekomendasi",
        "Masukkan budget & prioritas kriteria Anda — sistem akan menemukan investasi terbaik untuk Anda.",
    )

    df_all: pd.DataFrame = st.session_state.data.copy()

    # ── Panel Input ──────────────────────────────────────────────────────────
    with st.container():
        col_input, col_rank = st.columns([1, 1], gap="large")

        with col_input:
            render_section_label("💰 Budget Investasi")
            budget = st.number_input(
                "Nominal Budget (Rp)",
                min_value=0,
                max_value=100_000_000,
                value=500_000,
                step=10_000,
                format="%d",
                help="Instrumen dengan modal minimum di atas budget ini akan disaring keluar.",
            )
            st.caption(f"Budget Anda: **Rp {budget:,.0f}**")

            n_eligible = (df_all["K2"] <= budget).sum()
            if n_eligible == 0:
                st.warning("⚠️ Tidak ada instrumen yang sesuai budget. Coba naikkan budget Anda.")
            else:
                st.success(f"✅ {n_eligible} instrumen lolos filter budget.")

        with col_rank:
            render_section_label("🎯 Susun Prioritas Kriteria (1 = Terpenting)")
            render_info_box(
                "Pastikan setiap kriteria mendapat nomor unik 1–6. "
                "Sistem menggunakan metode ROC untuk mengonversi ranking ini ke bobot."
            )

            criteria_labels = {k: f"{k} — {v['name']}" for k, v in CRITERIA_INFO.items()}
            ranking = {}
            used_ranks: list[int] = []
            rank_valid = True

            for k, label in criteria_labels.items():
                r = st.selectbox(
                    label,
                    options=[1, 2, 3, 4, 5, 6],
                    key=f"rank_{k}",
                )
                ranking[k] = r
                used_ranks.append(r)

            # Validasi ranking unik
            if len(set(used_ranks)) < 6:
                st.error("❗ Duplikasi ranking terdeteksi. Pastikan setiap kriteria memiliki ranking berbeda.")
                rank_valid = False

    st.markdown("<hr style='border-color:var(--border);margin:28px 0;'>", unsafe_allow_html=True)

    # ── Proses & Output ──────────────────────────────────────────────────────
    if n_eligible == 0 or not rank_valid:
        st.info("Lengkapi input di atas untuk melihat rekomendasi.")
        return

    # Filter budget
    df_filtered = df_all[df_all["K2"] <= budget].copy().reset_index(drop=True)

    if len(df_filtered) < 3:
        st.warning(
            f"Hanya {len(df_filtered)} instrumen lolos filter. "
            "Sistem tetap menampilkan yang tersedia."
        )

    # Hitung ROC
    roc_weights = compute_roc_weights(ranking)

    # Hitung TOPSIS
    result_df, _steps = compute_topsis(df_filtered, roc_weights, CRITERIA_INFO)

    # Simpan ke session state untuk Halaman Transparansi
    st.session_state["last_result"]   = result_df
    st.session_state["last_steps"]    = _steps
    st.session_state["last_weights"]  = roc_weights
    st.session_state["last_ranking"]  = ranking
    st.session_state["last_filtered"] = df_filtered

    # ── Tampilkan Bobot ROC singkat ──────────────────────────────────────────
    render_section_label("⚖️ Bobot ROC Hasil Konversi")
    weight_cols = st.columns(6)
    for i, (k, w) in enumerate(roc_weights.items()):
        with weight_cols[i]:
            st.metric(
                label=CRITERIA_INFO[k]["name"],
                value=f"{w:.4f}",
                delta=f"Rank {ranking[k]}",
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Top 3 Recommendation Cards ───────────────────────────────────────────
    render_section_label("🏆 Top 3 Rekomendasi Terbaik")
    top3 = result_df.head(3)
    max_score = top3["Skor C*"].max()

    if len(top3) >= 3:
        c1, c2, c3 = st.columns(3, gap="medium")
        cols = [c1, c2, c3]
        for i, (_, row) in enumerate(top3.iterrows()):
            with cols[i]:
                render_recommendation_card(i + 1, row, max_score)
    else:
        for i, (_, row) in enumerate(top3.iterrows()):
            render_recommendation_card(i + 1, row, max_score)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Full ranking table ───────────────────────────────────────────────────
    with st.expander("📊 Lihat Tabel Lengkap Seluruh Instrumen yang Lolos"):
        display_cols = ["Ranking", "Nama Produk", "Jenis Aset",
                        "K1", "K2", "K3", "K4", "K5", "K6",
                        "D+", "D-", "Skor C*"]
        st.dataframe(
            result_df[display_cols].rename(columns={
                "K1": "Risiko", "K2": "Modal Min (Rp)",
                "K3": "Return (%)", "K4": "Likuiditas",
                "K5": "Biaya (%)", "K6": "Fleksibilitas",
            }),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown('<div class="footer">SPK InvestSmart · Metode ROC + TOPSIS · Data bersifat edukatif, bukan saran investasi resmi.</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# 7.  HALAMAN 2 — DATA MASTER INSTRUMEN
# ─────────────────────────────────────────────────────────────────────────────

def page_data_master():
    render_page_header(
        "🗂️ Data Master Instrumen",
        "Kelola data instrumen investasi. Perubahan akan langsung memengaruhi perhitungan rekomendasi.",
    )

    render_info_box(
        "Anda dapat mengedit nilai langsung di tabel, menambah baris baru, atau menghapus baris. "
        "Klik <b>Simpan Perubahan</b> untuk menerapkan ke sesi aktif."
    )

    df: pd.DataFrame = st.session_state.data.copy()

    # ── Data Editor ──────────────────────────────────────────────────────────
    render_section_label("📋 Editor Tabel Instrumen")

    edited_df = st.data_editor(
        df,
        use_container_width=True,
        num_rows="dynamic",
        column_config={
            "Nama Produk":  st.column_config.TextColumn("Nama Produk", width="large"),
            "Jenis Aset":   st.column_config.SelectboxColumn(
                "Jenis Aset",
                options=[
                    "Reksa Dana Pasar Uang", "Reksa Dana Pendapatan Tetap",
                    "Reksa Dana Saham", "Saham Blue Chip", "Saham Growth",
                    "Obligasi Ritel Negara", "Savings Bond Ritel", "Emas",
                    "Deposito Bank", "P2P Lending", "Kripto", "Lainnya",
                ],
                width="medium",
            ),
            "K1": st.column_config.NumberColumn("K1 Risiko (1-5)",      min_value=1, max_value=5, step=1),
            "K2": st.column_config.NumberColumn("K2 Modal Min (Rp)",     min_value=0, format="Rp %,.0f"),
            "K3": st.column_config.NumberColumn("K3 Return % (1 thn)",   min_value=0.0, format="%.2f%%"),
            "K4": st.column_config.NumberColumn("K4 Likuiditas (1-5)",   min_value=1, max_value=5, step=1),
            "K5": st.column_config.NumberColumn("K5 Biaya/Pajak %",      min_value=0.0, format="%.2f%%"),
            "K6": st.column_config.NumberColumn("K6 Fleksibilitas (1-5)",min_value=1, max_value=5, step=1),
        },
        hide_index=True,
        key="data_editor_widget",
    )

    st.markdown("<br>", unsafe_allow_html=True)
    col_save, col_reset, _ = st.columns([1, 1, 4])

    with col_save:
        if st.button("💾 Simpan Perubahan", type="primary", use_container_width=True):
            st.session_state.data = edited_df.reset_index(drop=True)
            st.success("✅ Data berhasil diperbarui!")
            st.rerun()

    with col_reset:
        if st.button("🔄 Reset ke Default", use_container_width=True):
            st.session_state.data = load_default_data()
            st.success("✅ Data direset ke data dummy bawaan.")
            st.rerun()

    # ── Upload CSV ───────────────────────────────────────────────────────────
    st.markdown("<hr style='border-color:var(--border);margin:24px 0;'>", unsafe_allow_html=True)
    render_section_label("📤 Upload Dataset CSV")
    st.caption(
        "Format kolom yang dibutuhkan: "
        "`Nama Produk, Jenis Aset, K1, K2, K3, K4, K5, K6`"
    )

    uploaded = st.file_uploader(
        "Upload file dataset_investasi.csv",
        type=["csv"],
        label_visibility="collapsed",
    )

    if uploaded:
        try:
            df_upload = pd.read_csv(uploaded)
            missing = [c for c in CSV_COLUMNS if c not in df_upload.columns]
            if missing:
                st.error(f"Kolom berikut tidak ditemukan di CSV: {missing}")
            else:
                st.session_state.data = df_upload[CSV_COLUMNS].reset_index(drop=True)
                st.success(f"✅ Dataset dimuat: {len(df_upload)} instrumen ditemukan.")
                st.rerun()
        except Exception as e:
            st.error(f"Gagal membaca CSV: {e}")

    # ── Statistik Ringkas ────────────────────────────────────────────────────
    st.markdown("<hr style='border-color:var(--border);margin:24px 0;'>", unsafe_allow_html=True)
    render_section_label("📊 Statistik Ringkas Dataset")

    s_col = st.columns(4)
    data_now = st.session_state.data
    with s_col[0]:
        st.metric("Total Instrumen", len(data_now))
    with s_col[1]:
        st.metric("Return Rata-rata", f"{data_now['K3'].mean():.2f}%")
    with s_col[2]:
        st.metric("Modal Min. Terendah", f"Rp {data_now['K2'].min():,.0f}")
    with s_col[3]:
        st.metric("Jenis Aset Unik", data_now["Jenis Aset"].nunique())


# ─────────────────────────────────────────────────────────────────────────────
# 8.  HALAMAN 3 — TRANSPARANSI ALGORITMA
# ─────────────────────────────────────────────────────────────────────────────

def page_transparansi():
    render_page_header(
        "🔬 Transparansi Algoritma",
        "Lihat setiap langkah matematis dari ROC dan TOPSIS secara detail.",
    )

    if "last_result" not in st.session_state:
        render_info_box(
            "Belum ada hasil perhitungan. Buka <b>Dashboard Rekomendasi</b> terlebih dahulu "
            "dan pastikan ada instrumen yang lolos filter budget."
        )
        return

    result_df: pd.DataFrame   = st.session_state["last_result"]
    steps: dict               = st.session_state["last_steps"]
    roc_weights: dict         = st.session_state["last_weights"]
    ranking: dict             = st.session_state["last_ranking"]
    df_filtered: pd.DataFrame = st.session_state["last_filtered"]

    criteria_keys = list(CRITERIA_INFO.keys())

    # ── BAGIAN A : ROC ───────────────────────────────────────────────────────
    st.markdown("## ⚖️ Bagian A — Metode ROC (Rank Order Centroid)")
    st.markdown(
        r"""
        **Formula ROC:**  
        $$w_j = \frac{1}{n} \sum_{k=j}^{n} \frac{1}{k}$$  
        di mana *j* adalah posisi kriteria berdasarkan ranking kepentingan pengguna, *n* = 6 kriteria.
        """
    )

    st.markdown('<div class="algo-step"><h4>Langkah A.1 — Ranking Kriteria (Input Pengguna)</h4></div>', unsafe_allow_html=True)
    rank_table = pd.DataFrame({
        "Kriteria": [f"{k} — {CRITERIA_INFO[k]['name']}" for k in criteria_keys],
        "Tipe":     [CRITERIA_INFO[k]["type"].capitalize() for k in criteria_keys],
        "Ranking Pengguna": [ranking[k] for k in criteria_keys],
    }).sort_values("Ranking Pengguna").reset_index(drop=True)
    st.dataframe(rank_table, use_container_width=True, hide_index=True)

    st.markdown('<div class="algo-step"><h4>Langkah A.2 — Hasil Bobot ROC</h4></div>', unsafe_allow_html=True)
    weight_table = pd.DataFrame({
        "Kriteria":      [f"{k} — {CRITERIA_INFO[k]['name']}" for k in criteria_keys],
        "Ranking":       [ranking[k] for k in criteria_keys],
        "Bobot ROC (w)": [f"{roc_weights[k]:.6f}" for k in criteria_keys],
    }).sort_values("Ranking").reset_index(drop=True)
    st.dataframe(weight_table, use_container_width=True, hide_index=True)

    total_w = sum(roc_weights.values())
    st.caption(f"∑ Bobot = {total_w:.6f} (harus = 1.000000)")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── BAGIAN B : TOPSIS ────────────────────────────────────────────────────
    st.markdown("## 📐 Bagian B — Metode TOPSIS")

    # Step B.1 — Matriks Keputusan
    st.markdown('<div class="algo-step"><h4>Langkah B.1 — Matriks Keputusan (X)</h4></div>', unsafe_allow_html=True)
    decision_df = df_filtered[["Nama Produk"] + criteria_keys].set_index("Nama Produk")
    st.dataframe(decision_df.round(4), use_container_width=True)

    # Step B.2 — Matriks Ternormalisasi
    st.markdown('<div class="algo-step"><h4>Langkah B.2 — Matriks Ternormalisasi (r_ij)</h4></div>', unsafe_allow_html=True)
    st.caption("Formula: r_ij = x_ij / √(Σ x_ij²)")
    st.dataframe(steps["norm_matrix"].round(6), use_container_width=True)

    # Step B.3 — Matriks Ternormalisasi Terbobot
    st.markdown('<div class="algo-step"><h4>Langkah B.3 — Matriks Ternormalisasi Terbobot (v_ij = w_j · r_ij)</h4></div>', unsafe_allow_html=True)
    st.dataframe(steps["weighted_matrix"].round(6), use_container_width=True)

    # Step B.4 — Solusi Ideal
    st.markdown('<div class="algo-step"><h4>Langkah B.4 — Solusi Ideal Positif (A⁺) & Negatif (A⁻)</h4></div>', unsafe_allow_html=True)
    st.caption("Kriteria benefit: A⁺ = max, A⁻ = min | Kriteria cost: A⁺ = min, A⁻ = max")
    ideal_display = steps["ideal"].copy()
    ideal_display.index.name = "Kriteria"
    st.dataframe(ideal_display.round(6), use_container_width=True)

    # Step B.5 — Jarak
    st.markdown('<div class="algo-step"><h4>Langkah B.5 — Jarak ke Solusi Ideal (D⁺ & D⁻)</h4></div>', unsafe_allow_html=True)
    dist_df = result_df[["Nama Produk", "D+", "D-"]].set_index("Nama Produk")
    st.dataframe(dist_df.round(6), use_container_width=True)

    # Step B.6 — Nilai Preferensi Akhir
    st.markdown('<div class="algo-step"><h4>Langkah B.6 — Nilai Preferensi Akhir C* (Ranking TOPSIS)</h4></div>', unsafe_allow_html=True)
    st.caption("Formula: C* = D⁻ / (D⁺ + D⁻) | Semakin besar C*, semakin baik alternatif.")
    pref_df = (
        result_df[["Ranking", "Nama Produk", "Jenis Aset", "D+", "D-", "Skor C*"]]
        .set_index("Ranking")
        .sort_index()
    )
    st.dataframe(pref_df.round(6), use_container_width=True)

    st.success(
        "✅ Proses selesai. "
        f"Instrumen terbaik: **{result_df.iloc[0]['Nama Produk']}** dengan C* = {result_df.iloc[0]['Skor C*']:.6f}"
    )

    # ── Export hasil ─────────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    render_section_label("📥 Ekspor Hasil")
    csv_export = result_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Hasil TOPSIS (.csv)",
        data=csv_export,
        file_name="hasil_topsis.csv",
        mime="text/csv",
    )


# ─────────────────────────────────────────────────────────────────────────────
# 9.  SIDEBAR NAVIGASI
# ─────────────────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown(
            """
            <div style="padding:16px 0 24px;">
                <p style="color:var(--accent-gold);font-family:'DM Serif Display',serif;font-size:1.35rem;margin:0;">
                    📈 InvestSmart
                </p>
                <p style="color:var(--text-muted);font-size:0.78rem;margin:4px 0 0;">
                    SPK · ROC + TOPSIS
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        pages = {
            "Dashboard":      "🏠  Dashboard Rekomendasi",
            "Data Master":    "🗂️  Data Master Instrumen",
            "Transparansi":   "🔬  Transparansi Algoritma",
        }

        for key, label in pages.items():
            is_active = st.session_state.page == key
            btn_style = "primary" if is_active else "secondary"
            if st.button(label, key=f"nav_{key}", use_container_width=True, type=btn_style):
                st.session_state.page = key
                st.rerun()

        st.markdown("<hr style='border-color:var(--border);'>", unsafe_allow_html=True)

        # Info panel singkat
        st.markdown(
            f"""
            <div style="font-size:0.78rem;color:var(--text-muted);line-height:1.7;">
                <b style="color:var(--text-main);">Total Instrumen</b><br>
                {len(st.session_state.data)} produk dalam database<br><br>
                <b style="color:var(--text-main);">Metode</b><br>
                ROC → Bobot Kriteria<br>
                TOPSIS → Skor Alternatif<br><br>
                <b style="color:var(--text-main);">Kriteria</b><br>
                K1 Risiko · K2 Modal<br>
                K3 Return · K4 Likuiditas<br>
                K5 Biaya · K6 Fleksibilitas
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<hr style='border-color:var(--border);'>", unsafe_allow_html=True)
        st.caption("⚠️ Bersifat edukatif. Bukan saran investasi resmi.")


# ─────────────────────────────────────────────────────────────────────────────
# 10.  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    init_session_state()
    render_sidebar()

    page = st.session_state.page
    if page == "Dashboard":
        page_dashboard()
    elif page == "Data Master":
        page_data_master()
    elif page == "Transparansi":
        page_transparansi()


if __name__ == "__main__":
    main()
