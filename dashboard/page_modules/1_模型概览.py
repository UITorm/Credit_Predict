# ============================================================
# dashboard/page_modules/1_模型概览.py
# Page 1: Model Overview
# ============================================================

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

from utils import load_model
from i18n import t

model_dict = load_model()
features_list = model_dict['features']
threshold = st.session_state.get('threshold', 0.558)

# ==================== 顶部栏 ====================

col_back, col_title = st.columns([1, 11])

with col_back:
    if st.button(t('back'), key='back1', use_container_width=True,
                 type='secondary'):
        st.session_state.page = 'home'
        st.rerun()

with col_title:
    st.markdown(
        f'<h2 style="text-align: center; margin-top: 0;">{t("p1_title")}</h2>',
        unsafe_allow_html=True
    )
    st.markdown(
        f'<p style="text-align: center; color: #888;">{t("p1_subtitle")}</p>',
        unsafe_allow_html=True
    )

st.divider()

# ==================== 顶部：关键指标卡片 ====================

col1, col2, col3, col4 = st.columns(4)
col1.metric('AUC', '72.89%', help=t('p1_metric_auc_help'))
col2.metric('Recall', '57.04%', help=t('p1_metric_recall_help'))
col3.metric('F1', '44.47%', help=t('p1_metric_f1_help'))
col4.metric(t('p1_metric_default_rate'), '19.91%',
            help=t('p1_metric_default_rate_help'))

st.markdown('---')

# ==================== 中部：特征重要性 + 优化历程 ====================

col_left, col_right = st.columns(2)

col_feat = t('p1_col_feature')
col_imp = t('p1_col_importance')

with col_left:
    st.subheader(t('p1_feat_importance_title'))
    importance_data = {
        col_feat: ['subGrade', 'dti', 'monthly_burden', 'term', 'fico_mean',
                   'loanAmnt', 'balance_gap', 'regionCode', 'n6', 'n8'],
        col_imp: [0.188, 0.074, 0.073, 0.072, 0.057, 0.050, 0.040, 0.037, 0.035, 0.033]
    }
    df_imp = pd.DataFrame(importance_data)

    fig_imp = px.bar(
        df_imp, x=col_imp, y=col_feat, orientation='h',
        title=t('p1_feat_chart_title'),
        color=col_imp, color_continuous_scale='Reds',
        text=df_imp[col_imp].apply(lambda x: f'{x:.3f}')
    )
    fig_imp.update_traces(textposition='outside')
    fig_imp.update_layout(height=400, showlegend=False)
    st.plotly_chart(fig_imp, use_container_width=True)

with col_right:
    st.subheader(t('p1_opt_history_title'))
    stages = t('p1_stages')
    auc_values = [72.81, 73.04, 73.04, 72.89]
    f1_values = [44.06, 44.17, 44.41, 44.47]

    fig_opt = go.Figure()
    fig_opt.add_trace(go.Scatter(
        x=stages, y=auc_values, mode='lines+markers',
        name='AUC (%)', line=dict(color='#2ecc71', width=3),
        marker=dict(size=10)
    ))
    fig_opt.add_trace(go.Scatter(
        x=stages, y=f1_values, mode='lines+markers',
        name='F1 (%)', line=dict(color='#3498db', width=3),
        marker=dict(size=10), yaxis='y2'
    ))
    fig_opt.update_layout(
        height=400,
        yaxis=dict(title='AUC (%)', range=[70, 75]),
        yaxis2=dict(title='F1 (%)', range=[42, 47], overlaying='y', side='right'),
        legend=dict(orientation='h', yanchor='bottom', y=1.02)
    )
    st.plotly_chart(fig_opt, use_container_width=True)

# ==================== 底部：混淆矩阵 ====================

st.markdown('---')
st.subheader(t('p1_cm_title'))
st.caption(t('p1_cm_caption', thr=threshold))

cm_data = [[46551, 14804], [6356, 8898]]
labels_row = t('p1_cm_actual')
labels_col = t('p1_cm_pred')

fig_cm = px.imshow(
    cm_data,
    x=labels_col, y=labels_row,
    text_auto=True,
    color_continuous_scale='Blues',
    title=t('p1_cm_chart_title')
)
fig_cm.update_layout(height=350)
st.plotly_chart(fig_cm, use_container_width=True)

# 解读
st.caption(t('p1_cm_note'))
