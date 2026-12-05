# ============================================================
# dashboard/page_modules/2_单笔预测.py
# Page 2: Single Prediction
# ============================================================

import streamlit as st
import plotly.graph_objects as go
from utils import load_model, build_features, predict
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
        f'<h2 style="text-align: center; margin-top: 0;">{t("p2_title")}</h2>',
        unsafe_allow_html=True
    )
    st.markdown(
        f'<p style="text-align: center; color: #888;">{t("p2_subtitle")}</p>',
        unsafe_allow_html=True
    )

st.divider()


# ==================== 阈值滑块（最显眼位置） ====================

st.markdown(f"### {t('p2_threshold_title')}")
threshold = st.slider(
    t('p2_threshold_label'),
    min_value=0.10, max_value=0.90,
    value=0.558, step=0.01,
    help=t('p2_threshold_help')
)
st.caption(t('p2_threshold_note', thr=threshold))
st.markdown('---')

# 加载模型
model_dict = load_model()
features_list = model_dict['features']

# ==================== 输入表单 ====================

with st.form('predict_form'):
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(t('p2_group_loan'))
        loanAmnt = st.number_input(t('p2_loan_amount'), min_value=500, max_value=50000, value=15000, step=500)
        term = st.selectbox(t('p2_term'), ['3', '5'], index=0)
        st.markdown(t('p2_group_credit'))
        subGrade = st.selectbox(t('p2_grade'),
                                [f'{g}{i}' for g in ['A', 'B', 'C', 'D', 'E', 'F', 'G'] for i in range(1, 6)],
                                index=12)

    with col2:
        st.markdown(t('p2_group_capacity'))
        annualIncome = st.number_input(t('p2_income'), min_value=5000, max_value=500000, value=60000, step=1000)
        dti = st.slider(t('p2_dti'), min_value=0.0, max_value=40.0, value=20.0, step=0.5)
        employmentLength = st.slider(t('p2_emp_len'), min_value=0, max_value=10, value=5, step=1)
        st.markdown(t('p2_group_other'))
        regionCode = st.number_input(t('p2_region'), min_value=0, max_value=50, value=10, step=1)
        openAcc = st.number_input(t('p2_open_acc'), min_value=0, max_value=50, value=8, step=1)

    submitted = st.form_submit_button(t('p2_submit'))

# ==================== 预测结果 ====================

if submitted:
    raw_input = {
        'loanAmnt': loanAmnt,
        'term': term,
        'subGrade': subGrade,
        'annualIncome': annualIncome,
        'dti': dti,
        'employmentLength': employmentLength,
        'regionCode': regionCode,
        'openAcc': openAcc,
    }

    df_features = build_features(raw_input, features_list)
    proba, decision, risk = predict(df_features, model_dict, threshold)
    proba_val = float(proba[0])
    decision_val = t(f'decision_{decision[0]}')
    risk_val = t(f'risk_{risk[0]}')

    st.markdown('---')
    col_gauge, col_info = st.columns([1, 1])

    with col_gauge:
        fig = go.Figure(go.Indicator(
            mode='gauge+number+delta',
            value=proba_val * 100,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': t('p2_gauge_title')},
            delta={'reference': threshold * 100, 'increasing': {'color': 'red'}},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': '#e74c3c' if proba_val >= threshold else '#27ae60'},
                'steps': [
                    {'range': [0, 30], 'color': '#d5f5e3'},
                    {'range': [30, 60], 'color': '#fdebd0'},
                    {'range': [60, 100], 'color': '#fadbd8'},
                ],
                'threshold': {
                    'line': {'color': 'black', 'width': 3},
                    'thickness': 0.75,
                    'value': threshold * 100
                }
            }
        ))
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)

    with col_info:
        st.markdown(f"### {t('p2_risk_label', risk=risk_val)}")
        st.markdown(f"### {t('p2_decision_label', decision=decision_val)}")

        if proba_val >= threshold:
            st.error(t('p2_proba_ge', p=proba_val * 100, thr=threshold * 100))
        else:
            st.success(t('p2_proba_lt', p=proba_val * 100, thr=threshold * 100))

        st.markdown(f'''
        | {t('p2_table_item')} | {t('p2_table_value')} |
        |------|------|
        | {t('p2_row_loan')} | ${loanAmnt:,} |
        | {t('p2_row_term')} | {t('p2_years', term=term)} |
        | {t('p2_row_grade')} | {subGrade} |
        | {t('p2_row_income')} | ${annualIncome:,} |
        | DTI | {dti:.1f}% |
        ''')
