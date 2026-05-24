"""
app.py
───────
Giao diện Streamlit cho hệ thống dự đoán thư viện.
Pipeline: SVM (xác suất trả đúng hạn) → KNN (quyết định cho mượn)
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from src.config import (
    NGHE_NGHIEP_MAP, KNN_K, SVM_PROBA_THRESHOLD,
    KNN_APPROVE_RATIO, FEATURE_COLS
)
from src.utils import build_user_features, format_currency, load_books
from src.svm_classifier import predict_return_probability, get_metrics
from src.knn_recommender import decide_loan

# ─────────────────────────────────────────────────────────────────────────────
# CẤU HÌNH TRANG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Library Prediction System",
    layout="wide",
    page_icon="📚"
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=DM+Sans:wght@300;400;500&display=swap');
:root{--bg:#0d1117;--surface:#161b22;--surface2:#1e2530;--border:#2a3140;
      --accent:#e8b86d;--accent2:#c47f2e;--text:#e6edf3;--muted:#8b949e;
      --green:#3fb950;--red:#f85149;--radius:12px;}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;background-color:var(--bg)!important;color:var(--text)!important;}
#MainMenu,footer,header{visibility:hidden;}
.block-container{padding:2rem 3rem 4rem!important;max-width:1280px;}
.hero{background:linear-gradient(135deg,#0d1117 0%,#1a2236 60%,#1a1506 100%);
      border:1px solid var(--border);border-radius:18px;padding:2.5rem 3rem;margin-bottom:0;position:relative;overflow:hidden;}
.hero::before{content:"";position:absolute;inset:0;
  background:radial-gradient(ellipse 60% 80% at 80% 50%,rgba(232,184,109,.08) 0%,transparent 70%);pointer-events:none;}
.hero-eyebrow{font-size:.75rem;letter-spacing:.18em;text-transform:uppercase;color:var(--accent);margin-bottom:.5rem;}
.hero-title{font-family:'Playfair Display',serif;font-size:clamp(1.8rem,3vw,2.6rem);font-weight:700;color:var(--text);line-height:1.15;margin:0 0 .5rem;}
.hero-title span{color:var(--accent);}
.hero-sub{color:var(--muted);font-size:.9rem;}
[data-testid="stSidebar"]{background:var(--surface)!important;border-right:1px solid var(--border)!important;}
[data-testid="stSidebar"]>div{padding:1.5rem 1.2rem;}
.sidebar-heading{font-family:'Playfair Display',serif;font-size:1.1rem;color:var(--accent);
  margin-bottom:1.2rem;padding-bottom:.6rem;border-bottom:1px solid var(--border);}
.sidebar-section{font-size:.7rem;letter-spacing:.12em;text-transform:uppercase;
  color:var(--muted);margin:1.2rem 0 .5rem;font-weight:500;}
label[data-testid="stWidgetLabel"] p{color:var(--muted)!important;font-size:.8rem!important;letter-spacing:.06em;text-transform:uppercase;}
[data-testid="stSelectbox"]>div>div,[data-testid="stNumberInput"]>div>div>input{
  background:var(--surface2)!important;border:1px solid var(--border)!important;
  border-radius:var(--radius)!important;color:var(--text)!important;}
div.stButton>button{width:100%;background:linear-gradient(135deg,var(--accent2),var(--accent))!important;
  color:#0d1117!important;font-weight:600!important;border:none!important;border-radius:var(--radius)!important;
  padding:.75rem 1rem!important;font-size:.88rem!important;transition:opacity .2s,transform .15s!important;}
div.stButton>button:hover{opacity:.88;transform:translateY(-1px);}
[data-testid="stTabs"] [data-baseweb="tab-list"]{background:var(--surface)!important;
  border-bottom:1px solid var(--border)!important;border-radius:var(--radius) var(--radius) 0 0!important;
  gap:0!important;padding:0 1rem!important;}
[data-testid="stTabs"] [data-baseweb="tab"]{background:transparent!important;color:var(--muted)!important;
  font-size:.85rem!important;font-weight:500!important;padding:.8rem 1.2rem!important;
  border-bottom:2px solid transparent!important;}
[data-testid="stTabs"] [aria-selected="true"]{color:var(--accent)!important;border-bottom-color:var(--accent)!important;}
[data-testid="stTabPanel"]{background:var(--surface)!important;border:1px solid var(--border)!important;
  border-top:none!important;border-radius:0 0 var(--radius) var(--radius)!important;padding:1.8rem 2rem!important;}
.result-card{background:var(--surface);border:1px solid var(--border);border-radius:16px;
  padding:1.5rem 2rem;margin-bottom:1.2rem;position:relative;overflow:hidden;}
.result-card::after{content:"";position:absolute;top:0;left:0;right:0;height:3px;
  background:linear-gradient(90deg,var(--accent2),var(--accent));}
.approve-card{background:rgba(63,185,80,.08);border:1px solid rgba(63,185,80,.3);border-radius:16px;padding:1.5rem 2rem;margin-bottom:1.2rem;}
.reject-card{background:rgba(248,81,73,.08);border:1px solid rgba(248,81,73,.3);border-radius:16px;padding:1.5rem 2rem;margin-bottom:1.2rem;}
.section-head{display:flex;align-items:center;gap:.8rem;font-family:'Playfair Display',serif;
  font-size:1.1rem;color:var(--text);margin:1.8rem 0 1rem;}
.section-head::after{content:"";flex:1;height:1px;background:var(--border);}
.metric-card{background:var(--surface2);border:1px solid var(--border);border-radius:var(--radius);
  padding:1rem;text-align:center;}
.metric-val{font-family:'Playfair Display',serif;font-size:1.8rem;font-weight:700;color:var(--accent);}
.metric-lbl{color:var(--muted);font-size:.78rem;text-transform:uppercase;letter-spacing:.06em;}
.neighbor-row{display:flex;align-items:center;gap:1rem;background:var(--surface2);
  border:1px solid var(--border);border-radius:var(--radius);padding:.65rem 1rem;margin-bottom:.4rem;}
.pipeline-step{display:flex;align-items:flex-start;gap:1rem;padding:.8rem 0;
  border-bottom:1px solid var(--border);}
.step-num{width:28px;height:28px;border-radius:50%;background:var(--accent);color:#0d1117;
  font-weight:700;font-size:.85rem;display:flex;align-items:center;justify-content:center;flex-shrink:0;}
[data-testid="stAlert"]{background:var(--surface2)!important;border:1px solid var(--border)!important;
  border-radius:var(--radius)!important;color:var(--text)!important;}
div[data-testid="stMetric"]{background:var(--surface2);border:1px solid var(--border);border-radius:var(--radius);padding:.8rem 1rem;}
div[data-testid="stMetric"] label{color:var(--muted)!important;font-size:.75rem!important;text-transform:uppercase;}
div[data-testid="stMetric"] [data-testid="stMetricValue"]{color:var(--accent)!important;font-size:1.4rem!important;font-weight:600!important;}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────────────────────────────
if "svm_result"  not in st.session_state: st.session_state.svm_result  = None
if "knn_result"  not in st.session_state: st.session_state.knn_result  = None
if "user_input"  not in st.session_state: st.session_state.user_input  = None

# ─────────────────────────────────────────────────────────────────────────────
# HERO
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-eyebrow">Pipeline: SVM → KNN  |  Scikit-Learn</div>
  <div class="hero-title">📚 Library <span>Prediction</span> System</div>
  <div class="hero-sub">Dự đoán khả năng trả sách đúng hạn (SVM) → Quyết định cho mượn (KNN)</div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR — NHẬP THÔNG TIN
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-heading">👤 Thông tin người mượn</div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">thông tin cá nhân</div>', unsafe_allow_html=True)
    tuoi     = st.number_input("Tuổi:", min_value=15, max_value=80, value=25, step=1)
    thu_nhap = st.number_input("Thu nhập (VNĐ/tháng):", min_value=1_000_000,
                               max_value=50_000_000, value=6_000_000, step=500_000)
    thang    = st.selectbox("Tháng đăng ký:", list(range(1, 13)),
                            format_func=lambda x: f"Tháng {x}")

    st.markdown('<div class="sidebar-section">nghề nghiệp</div>', unsafe_allow_html=True)
    nghe_nghiep = st.selectbox("Nghề nghiệp:", list(NGHE_NGHIEP_MAP.keys()))

    st.markdown('<div class="sidebar-section">sách muốn mượn</div>', unsafe_allow_html=True)
    books_df  = load_books()
    book_list = books_df["TenSach"].tolist() if not books_df.empty else ["Không có dữ liệu"]
    ten_sach  = st.selectbox("Tên sách:", book_list)

    st.markdown("<br>", unsafe_allow_html=True)
    run_btn = st.button("🚀 Chạy Pipeline Dự đoán")

# ─────────────────────────────────────────────────────────────────────────────
# XỬ LÝ KHI BẤM NÚT
# ─────────────────────────────────────────────────────────────────────────────
if run_btn:
    features = build_user_features(tuoi, thu_nhap, thang, nghe_nghiep)
    st.session_state.user_input = {
        "tuoi": tuoi, "thu_nhap": thu_nhap,
        "thang": thang, "nghe_nghiep": nghe_nghiep,
        "ten_sach": ten_sach, "features": features
    }
    st.session_state.svm_result = predict_return_probability(features)
    # KNN chỉ chạy nếu SVM đủ điều kiện
    if st.session_state.svm_result["eligible"]:
        st.session_state.knn_result = decide_loan(features)
    else:
        st.session_state.knn_result = None

# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
tab_pipeline, tab_stats, tab_data = st.tabs([
    "🔍 Kết quả Pipeline",
    "📊 Thống kê & Model",
    "📋 Dữ liệu"
])

# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — KẾT QUẢ PIPELINE
# ════════════════════════════════════════════════════════════════════════════
with tab_pipeline:
    if st.session_state.svm_result is None:
        st.markdown("""
        <div style="text-align:center;padding:4rem 2rem;color:var(--muted);">
            <div style="font-size:3rem;margin-bottom:1rem;">🔍</div>
            <div style="font-family:'Playfair Display',serif;font-size:1.2rem;color:var(--text);margin-bottom:.5rem;">Sẵn sàng phân tích</div>
            <div style="font-size:.9rem;">Nhập thông tin người mượn ở thanh bên, rồi nhấn <strong style="color:var(--accent);">Chạy Pipeline</strong>.</div>
        </div>""", unsafe_allow_html=True)
    else:
        u   = st.session_state.user_input
        svm = st.session_state.svm_result
        knn = st.session_state.knn_result

        # ── Thông tin người mượn ─────────────────────────────────────────
        st.markdown('<div class="section-head">👤 Thông tin người mượn</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Tuổi",        u["tuoi"])
        c2.metric("Thu nhập",    format_currency(u["thu_nhap"]))
        c3.metric("Tháng ĐK",    f"Tháng {u['thang']}")
        c4.metric("Nghề nghiệp", u["nghe_nghiep"])

        # ── BƯỚC 1: SVM ──────────────────────────────────────────────────
        st.markdown('<div class="section-head">🤖 Bước 1 — SVM: Dự đoán trả sách</div>', unsafe_allow_html=True)

        proba_pct = svm["proba_on_time"] * 100
        svm_color = "#3fb950" if svm["eligible"] else "#f85149"

        col_svm1, col_svm2 = st.columns([2, 1])
        with col_svm1:
            st.markdown(f"""
            <div class="result-card">
                <div style="font-size:.75rem;letter-spacing:.1em;text-transform:uppercase;
                     color:var(--muted);margin-bottom:.6rem;">Kết quả SVM (kernel={st.session_state.svm_result and 'rbf'})</div>
                <div style="font-size:1.5rem;font-weight:700;color:{svm_color};">{svm['label']}</div>
                <div style="margin-top:.8rem;color:var(--muted);font-size:.85rem;">
                    Xác suất trả đúng hạn: <strong style="color:var(--accent)">{proba_pct:.1f}%</strong>
                    &nbsp;·&nbsp; Ngưỡng tối thiểu: {SVM_PROBA_THRESHOLD*100:.0f}%
                </div>
            </div>""", unsafe_allow_html=True)

            # Progress bar xác suất
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=proba_pct,
                number={"suffix": "%", "font": {"color": "#e6edf3", "size": 28}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#8b949e"},
                    "bar": {"color": svm_color},
                    "bgcolor": "#1e2530",
                    "threshold": {
                        "line": {"color": "#e8b86d", "width": 3},
                        "thickness": 0.8,
                        "value": SVM_PROBA_THRESHOLD * 100
                    },
                    "steps": [
                        {"range": [0, SVM_PROBA_THRESHOLD*100], "color": "rgba(248,81,73,.15)"},
                        {"range": [SVM_PROBA_THRESHOLD*100, 100], "color": "rgba(63,185,80,.15)"},
                    ]
                }
            ))
            fig_gauge.update_layout(
                height=220, margin=dict(t=10, b=10, l=20, r=20),
                paper_bgcolor="#161b22", font=dict(color="#e6edf3", family="DM Sans")
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

        with col_svm2:
            st.markdown(f"""
            <div class="metric-card" style="margin-bottom:.8rem;">
                <div class="metric-val">{proba_pct:.1f}%</div>
                <div class="metric-lbl">Trả đúng hạn</div>
            </div>
            <div class="metric-card" style="margin-bottom:.8rem;">
                <div class="metric-val">{svm['proba_late']*100:.1f}%</div>
                <div class="metric-lbl">Trễ hạn</div>
            </div>
            <div class="metric-card">
                <div class="metric-val" style="color:{'var(--green)' if svm['eligible'] else 'var(--red)'};">
                    {'✅ Đủ điều kiện' if svm['eligible'] else '❌ Không đủ'}
                </div>
                <div class="metric-lbl">Chuyển sang KNN</div>
            </div>""", unsafe_allow_html=True)

        # ── BƯỚC 2: KNN ──────────────────────────────────────────────────
        st.markdown('<div class="section-head">🔗 Bước 2 — KNN: Quyết định cho mượn</div>', unsafe_allow_html=True)

        if not svm["eligible"]:
            st.markdown(f"""
            <div class="reject-card">
                <div style="font-size:1.3rem;font-weight:700;color:var(--red);">❌ BỊ TỪ CHỐI TRƯỚC KHI VÀO KNN</div>
                <div style="color:var(--muted);margin-top:.5rem;font-size:.88rem;">
                    Xác suất trả đúng hạn ({proba_pct:.1f}%) thấp hơn ngưỡng tối thiểu
                    ({SVM_PROBA_THRESHOLD*100:.0f}%) → Pipeline dừng, không cần chạy KNN.
                </div>
            </div>""", unsafe_allow_html=True)
        else:
            approve_pct = knn["approve_ratio"] * 100
            card_class  = "approve-card" if knn["approved"] else "reject-card"
            dec_color   = "var(--green)" if knn["approved"] else "var(--red)"

            col_k1, col_k2 = st.columns([3, 1])
            with col_k1:
                st.markdown(f"""
                <div class="{card_class}">
                    <div style="font-size:1.4rem;font-weight:700;color:{dec_color};">
                        {knn['decision_label']}
                    </div>
                    <div style="color:var(--muted);margin-top:.5rem;font-size:.88rem;">
                        📖 Sách: <strong style="color:var(--text)">{u['ten_sach']}</strong>
                    </div>
                    <div style="color:var(--muted);margin-top:.3rem;font-size:.85rem;">
                        {knn['reason']}
                    </div>
                </div>""", unsafe_allow_html=True)

                # Bảng láng giềng
                st.markdown(f"**{KNN_K} láng giềng gần nhất (Euclidean distance sau scale):**")
                neighbors_df = pd.DataFrame(knn["neighbors"])
                if not neighbors_df.empty:
                    neighbors_df["ThuNhap"] = neighbors_df["ThuNhap"].apply(format_currency)
                    st.dataframe(
                        neighbors_df,
                        use_container_width=True,
                        hide_index=True
                    )

            with col_k2:
                st.markdown(f"""
                <div class="metric-card" style="margin-bottom:.8rem;">
                    <div class="metric-val">{approve_pct:.0f}%</div>
                    <div class="metric-lbl">Tỉ lệ trả đúng hạn</div>
                </div>
                <div class="metric-card" style="margin-bottom:.8rem;">
                    <div class="metric-val">{knn['on_time_count']}/{knn['total_neighbors']}</div>
                    <div class="metric-lbl">Láng giềng tốt</div>
                </div>
                <div class="metric-card">
                    <div class="metric-val">K = {KNN_K}</div>
                    <div class="metric-lbl">Số láng giềng</div>
                </div>""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — THỐNG KÊ & MODEL
# ════════════════════════════════════════════════════════════════════════════
with tab_stats:
    metrics = get_metrics()

    st.markdown('<div class="section-head">📈 Hiệu suất SVM (trên tập Test)</div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy",  f"{metrics['accuracy']*100:.1f}%")
    m2.metric("Precision", f"{metrics['precision']*100:.1f}%")
    m3.metric("Recall",    f"{metrics['recall']*100:.1f}%")
    m4.metric("F1-Score",  f"{metrics['f1']*100:.1f}%")

    st.markdown('<div class="section-head">⚙️ Tham số Pipeline</div>', unsafe_allow_html=True)
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        st.markdown("**SVM**")
        st.markdown(f"- Kernel: `rbf`")
        st.markdown(f"- C (Regularization): `1.0`")
        st.markdown(f"- Gamma: `scale`")
        st.markdown(f"- Ngưỡng xác suất tối thiểu: `{SVM_PROBA_THRESHOLD}`")
    with col_p2:
        st.markdown("**KNN**")
        st.markdown(f"- K (láng giềng): `{KNN_K}`")
        st.markdown(f"- Metric: `Euclidean`")
        st.markdown(f"- Ngưỡng duyệt: `{KNN_APPROVE_RATIO*100:.0f}%` láng giềng trả đúng hạn")
        st.markdown(f"- Scaling: `StandardScaler` (cùng với SVM)")

    # Biểu đồ phân phối nghề nghiệp
    st.markdown('<div class="section-head">📊 Phân tích dữ liệu</div>', unsafe_allow_html=True)
    try:
        from src.preprocessor import load_raw_users, encode_nghe_nghiep
        df_raw = load_raw_users()

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            nghe_counts = df_raw["NgheNghiep"].value_counts()
            fig1 = go.Figure(go.Bar(
                x=nghe_counts.values, y=nghe_counts.index, orientation="h",
                marker=dict(color="#e8b86d"),
                hovertemplate="%{y}: %{x} người<extra></extra>"
            ))
            fig1.update_layout(
                title=dict(text="Số người theo nghề nghiệp", font=dict(color="#e6edf3", size=13), x=.5),
                paper_bgcolor="#161b22", plot_bgcolor="#161b22",
                font=dict(color="#e6edf3", family="DM Sans"),
                xaxis=dict(gridcolor="#2a3140", color="#8b949e"),
                yaxis=dict(color="#8b949e"),
                margin=dict(t=40, b=20, l=20, r=20), height=300
            )
            st.plotly_chart(fig1, use_container_width=True)

        with col_c2:
            target_counts = df_raw["DaTraSachDungHan"].value_counts()
            fig2 = go.Figure(go.Pie(
                labels=["Trả đúng hạn ✅", "Trễ hạn ❌"],
                values=[target_counts.get(1, 0), target_counts.get(0, 0)],
                hole=.5,
                marker=dict(colors=["#3fb950", "#f85149"], line=dict(color="#161b22", width=3)),
                textfont=dict(color="#e6edf3", size=13),
                hovertemplate="<b>%{label}</b><br>%{value} người (%{percent})<extra></extra>",
            ))
            fig2.update_layout(
                title=dict(text="Tỉ lệ trả sách đúng hạn", font=dict(color="#e6edf3", size=13), x=.5),
                paper_bgcolor="#161b22",
                font=dict(color="#e6edf3", family="DM Sans"),
                legend=dict(font=dict(color="#e6edf3"), bgcolor="rgba(0,0,0,0)"),
                margin=dict(t=40, b=20, l=20, r=20), height=300,
                annotations=[dict(text="Target", x=.5, y=.5, font_size=12, font_color="#e6edf3", showarrow=False)]
            )
            st.plotly_chart(fig2, use_container_width=True)

        # Scatter: Tuoi vs ThuNhap, màu theo target
        df_encoded = encode_nghe_nghiep(df_raw)
        colors = df_encoded["DaTraSachDungHan"].map({1: "#3fb950", 0: "#f85149"})
        fig3 = go.Figure()
        for label, color, val in [("Trả đúng hạn ✅", "#3fb950", 1), ("Trễ hạn ❌", "#f85149", 0)]:
            mask = df_encoded["DaTraSachDungHan"] == val
            fig3.add_trace(go.Scatter(
                x=df_encoded[mask]["Tuoi"],
                y=df_encoded[mask]["ThuNhap"],
                mode="markers",
                name=label,
                marker=dict(color=color, size=8, opacity=.8),
                hovertemplate="Tuổi: %{x}<br>Thu nhập: %{y:,.0f} VNĐ<extra></extra>"
            ))
        fig3.update_layout(
            title=dict(text="Phân bố Tuổi vs Thu nhập theo khả năng trả sách",
                       font=dict(color="#e6edf3", size=13), x=.5),
            paper_bgcolor="#161b22", plot_bgcolor="#161b22",
            font=dict(color="#e6edf3", family="DM Sans"),
            xaxis=dict(title="Tuổi", gridcolor="#2a3140", color="#8b949e"),
            yaxis=dict(title="Thu nhập (VNĐ)", gridcolor="#2a3140", color="#8b949e"),
            legend=dict(font=dict(color="#e6edf3"), bgcolor="rgba(0,0,0,0)"),
            margin=dict(t=50, b=40, l=60, r=20), height=340
        )
        st.plotly_chart(fig3, use_container_width=True)
    except Exception as e:
        st.warning(f"Không load được biểu đồ: {e}")

# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — DỮ LIỆU
# ════════════════════════════════════════════════════════════════════════════
with tab_data:
    st.markdown('<div class="section-head">👥 Dữ liệu người dùng</div>', unsafe_allow_html=True)
    try:
        from src.preprocessor import load_raw_users
        df_show = load_raw_users()
        df_show["ThuNhap_fmt"] = df_show["ThuNhap"].apply(format_currency)
        df_show["DaTraSachDungHan"] = df_show["DaTraSachDungHan"].map({1: "✅ Đúng hạn", 0: "❌ Trễ hạn"})
        st.dataframe(
            df_show[["UserID", "HoTen", "Tuoi", "ThuNhap_fmt", "Thang", "NgheNghiep", "DaTraSachDungHan"]].rename(
                columns={"ThuNhap_fmt": "ThuNhap"}
            ),
            use_container_width=True, hide_index=True
        )
        st.markdown(f"*Tổng: **{len(df_show)}** người dùng*")
    except Exception as e:
        st.warning(f"Không load được dữ liệu: {e}")

    st.markdown('<div class="section-head">📚 Danh sách sách</div>', unsafe_allow_html=True)
    books = load_books()
    if not books.empty:
        st.dataframe(books, use_container_width=True, hide_index=True)