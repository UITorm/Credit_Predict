# ============================================================
# dashboard/page_modules/3_批量分析.py
# Page 3: Batch Analysis
# ============================================================

import streamlit as st
import plotly.express as px
import pandas as pd

from utils import load_model, predict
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
        f'<h2 style="text-align: center; margin-top: 0;">{t("p3_title")}</h2>',
        unsafe_allow_html=True
    )
    st.markdown(
        f'<p style="text-align: center; color: #888;">{t("p3_subtitle")}</p>',
        unsafe_allow_html=True
    )

st.divider()


# 获取全局阈值
threshold = st.session_state.get('threshold', 0.558)

# 加载模型
model_dict = load_model()
features_list = model_dict['features']

# ==================== 文件上传 ====================

uploaded_file = st.file_uploader(
    t('p3_uploader'),
    type=['csv'],
    help=t('p3_uploader_help')
)

if uploaded_file is not None:
    df_input = pd.read_csv(uploaded_file)

    # 校验列名
    missing_cols = [c for c in features_list if c not in df_input.columns]

    if missing_cols:
        st.error(t('p3_missing_cols',
                   n=len(missing_cols),
                   cols=', '.join(missing_cols[:10])))
    else:
        st.success(t('p3_loaded', n=len(df_input)))

        # 预测
        df_features = df_input[features_list]
        proba, decision, risk = predict(df_features, model_dict, threshold)

        col_proba = t('p3_col_proba')
        col_risk = t('p3_col_risk')
        col_decision = t('p3_col_decision')

        risk_map = {
            'low': t('risk_low'),
            'medium': t('risk_medium'),
            'high': t('risk_high'),
        }

        df_input[col_proba] = proba
        df_input[col_risk] = [risk_map[r] for r in risk]
        df_input[col_decision] = [t(f'decision_{d}') for d in decision]

        # ==================== 摘要统计 ====================

        n_total = len(df_input)
        n_default = (proba >= threshold).sum()
        avg_proba = proba.mean()

        col1, col2, col3 = st.columns(3)
        col1.metric(t('p3_metric_total'), f'{n_total:,}')
        col2.metric(t('p3_metric_defaults'), f'{n_default:,}', f'{n_default / n_total * 100:.1f}%')
        col3.metric(t('p3_metric_avg_proba'), f'{avg_proba * 100:.1f}%')

        # ==================== 分布图 ====================

        st.markdown('---')
        col_left, col_right = st.columns(2)

        with col_left:
            st.subheader(t('p3_hist_title'))
            fig_hist = px.histogram(
                df_input, x=col_proba, nbins=40,
                color=df_input[col_proba] >= threshold,
                color_discrete_map={True: '#e74c3c', False: '#3498db'},
                labels={'color': t('p3_hist_legend')},
                title=t('p3_hist_chart_title')
            )
            fig_hist.add_vline(x=threshold, line_dash='dash', line_color='black',
                               annotation_text=t('p3_threshold_ann', thr=threshold))
            fig_hist.update_layout(height=350, showlegend=False)
            st.plotly_chart(fig_hist, use_container_width=True)

        with col_right:
            st.subheader(t('p3_risk_dist_title'))
            risk_counts = df_input[col_risk].value_counts()
            fig_pie = px.pie(
                values=risk_counts.values,
                names=risk_counts.index,
                color=risk_counts.index,
                color_discrete_map={
                    t('risk_low'): '#27ae60',
                    t('risk_medium'): '#f39c12',
                    t('risk_high'): '#e74c3c',
                },
                title=t('p3_risk_pie_title')
            )
            fig_pie.update_layout(height=350)
            st.plotly_chart(fig_pie, use_container_width=True)

        # ==================== 数据预览 ====================

        st.markdown('---')
        st.subheader(t('p3_preview_title'))
        st.dataframe(
            df_input[[col_proba, col_risk, col_decision]].head(20),
            use_container_width=True
        )

        # ==================== 下载 ====================

        csv = df_input.to_csv(index=False).encode('utf-8-sig')
        st.download_button(
            label=t('p3_download'),
            data=csv,
            file_name='prediction_results.csv',
            mime='text/csv'
        )
