# ============================================================
# dashboard/page_modules/4_业务策略模拟.py
# Page 4: Strategy Simulation - based on the real test set
# ============================================================

import streamlit as st
import plotly.graph_objects as go
import numpy as np
from utils import load_model, load_test_data, get_test_predictions
from sklearn.metrics import precision_score, recall_score, f1_score
from i18n import t

# ==================== 顶部栏 ====================

col_back, col_title = st.columns([1, 11])

with col_back:
    if st.button(t('back'), key='back1', use_container_width=True,
                 type='secondary'):
        st.session_state.page = 'home'
        st.rerun()

with col_title:
    st.markdown(
        f'<h2 style="text-align: center; margin-top: 0;">{t("p4_title")}</h2>',
        unsafe_allow_html=True
    )
    st.markdown(
        f'<p style="text-align: center; color: #888;">{t("p4_subtitle")}</p>',
        unsafe_allow_html=True
    )

st.divider()


# ==================== 阈值滑块（最显眼位置） ====================

st.markdown(f"### {t('p4_threshold_title')}")
threshold = st.slider(
    t('p4_threshold_label'),
    min_value=0.10, max_value=0.90,
    value=0.558, step=0.01,
    help=t('p4_threshold_help')
)

# 参考策略
col_ref1, col_ref2, col_ref3 = st.columns(3)
col_ref1.info(t('p4_ref_conservative'))
col_ref2.success(t('p4_ref_balanced'))
col_ref3.warning(t('p4_ref_aggressive'))

st.markdown('---')

# ==================== 加载真实测试集 ====================

with st.spinner(t('p4_spinner')):
    model_dict = load_model()
    X_test, y_test = load_test_data()
    proba = get_test_predictions(X_test)

n_total = len(y_test)
default_rate_true = y_test.mean()

st.caption(t('p4_test_caption', n=n_total, rate=default_rate_true * 100))

# ==================== 实时计算 ====================

y_pred = (proba >= threshold).astype(int)

tp = ((y_test == 1) & (y_pred == 1)).sum()
fp = ((y_test == 0) & (y_pred == 1)).sum()
fn = ((y_test == 1) & (y_pred == 0)).sum()
tn = ((y_test == 0) & (y_pred == 0)).sum()

recall_val = tp / (tp + fn) if (tp + fn) > 0 else 0
precision_val = tp / (tp + fp) if (tp + fp) > 0 else 0
f1_val = 2 * precision_val * recall_val / (precision_val + recall_val) if (precision_val + recall_val) > 0 else 0
n_pred_default = tp + fp

# ==================== 指标卡片 ====================

col1, col2, col3 = st.columns(3)
col1.metric(t('p4_metric_pred_defaults'), f'{n_pred_default:,}', f'{n_pred_default/n_total*100:.1f}%')
col2.metric(t('p4_metric_recall'), f'{recall_val*100:.1f}%')
col3.metric(t('p4_metric_precision'), f'{precision_val*100:.1f}%')

col4, col5, col6 = st.columns(3)
col4.metric(t('p4_metric_fn'), f'{fn:,}')
col5.metric(t('p4_metric_fp'), f'{fp:,}')
col6.metric(t('p4_metric_f1'), f'{f1_val*100:.2f}%')

# ==================== 阈值曲线（预计算） ====================

st.markdown('---')
st.subheader(t('p4_chart_title'))
st.caption(t('p4_chart_note'))


@st.cache_data
def compute_threshold_curve(proba, y_true, n_points=100):
    """预计算各阈值下的 Precision / Recall / F1（结果缓存，只计算一次）。"""
    thresh_range = np.linspace(0.1, 0.9, n_points)
    recalls = []
    precisions = []
    f1s = []
    for th in thresh_range:
        yp = (proba >= th).astype(int)
        recalls.append(recall_score(y_true, yp, zero_division=0))
        precisions.append(precision_score(y_true, yp, zero_division=0))
        f1s.append(f1_score(y_true, yp, zero_division=0))
    return thresh_range, precisions, recalls, f1s


thresh_range, precisions, recalls, f1s = compute_threshold_curve(proba, y_test)

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=thresh_range, y=precisions, mode='lines',
    name='Precision', line=dict(color='#3498db', width=2.5)
))
fig.add_trace(go.Scatter(
    x=thresh_range, y=recalls, mode='lines',
    name='Recall', line=dict(color='#e74c3c', width=2.5)
))
fig.add_trace(go.Scatter(
    x=thresh_range, y=f1s, mode='lines',
    name='F1', line=dict(color='#2ecc71', width=3)
))

fig.add_vline(
    x=threshold, line_dash='dash', line_color='black', line_width=2,
    annotation_text=t('p4_current_threshold_ann', thr=threshold),
    annotation_position='top right'
)

fig.update_layout(
    xaxis_title=t('p4_xaxis'),
    yaxis_title=t('p4_yaxis'),
    height=400,
    legend=dict(orientation='h', yanchor='bottom', y=1.02),
    hovermode='x unified'
)

st.plotly_chart(fig, use_container_width=True)

# ==================== 业务测算 ====================

st.markdown('---')
st.subheader(t('p4_impact_title'))

col_input1, col_input2 = st.columns(2)
with col_input1:
    monthly_volume = st.number_input(
        t('p4_monthly'),
        min_value=1000, max_value=100000,
        value=10000, step=1000
    )
with col_input2:
    avg_loan = st.number_input(
        t('p4_avg_loan'),
        min_value=1000, max_value=100000,
        value=15000, step=1000
    )

fn_ratio = fn / n_total
tp_ratio = tp / n_total

loss_no_model = monthly_volume * default_rate_true * avg_loan
loss_with_model = monthly_volume * fn_ratio * avg_loan
loss_reduced = loss_no_model - loss_with_model
loss_reduced_pct = loss_reduced / loss_no_model * 100 if loss_no_model > 0 else 0

col_r1, col_r2, col_r3 = st.columns(3)
col_r1.metric(t('p4_loss_no_model'), f'${loss_no_model:,.0f}')
col_r2.metric(t('p4_loss_with_model'), f'${loss_with_model:,.0f}',
              f'-{loss_reduced_pct:.1f}%')
col_r3.metric(t('p4_loss_reduced'), f'${loss_reduced:,.0f}')

st.caption(t('p4_impact_note',
             rate=default_rate_true * 100,
             loan=avg_loan,
             tp=tp_ratio * 100,
             fn=fn_ratio * 100))
