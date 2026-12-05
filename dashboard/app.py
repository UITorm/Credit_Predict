# ============================================================
# dashboard/app.py
# Credit Default Prediction - home routing
# ============================================================

import streamlit as st
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(
    page_title='Credit Default Prediction',
    layout='wide',
    initial_sidebar_state='collapsed'
)

# ==================== 初始化状态 ====================

if 'page' not in st.session_state:
    st.session_state.page = 'home'

if 'lang' not in st.session_state:
    st.session_state.lang = 'en'

from i18n import t

# ==================== 侧边栏 ====================

st.sidebar.markdown('### Language / 语言')
lang_choice = st.sidebar.radio(
    'Language / 语言',
    ['English', '中文'],
    index=0 if st.session_state.lang == 'en' else 1,
    label_visibility='collapsed'
)
st.session_state.lang = 'en' if lang_choice == 'English' else 'zh'

st.sidebar.markdown('---')
st.sidebar.markdown(f"## {t('side_title')}")
st.sidebar.caption(t('side_subtitle'))
st.sidebar.caption(t('side_meta'))
st.sidebar.markdown('---')
st.sidebar.caption(t('side_data_source'))

# ==================== 首页 ====================

if st.session_state.page == 'home':

    st.markdown(
        f'<h1 style="text-align: center;">{t("home_title")}</h1>',
        unsafe_allow_html=True
    )
    st.markdown(
        f'<p style="text-align: center; color: #666;">{t("home_subtitle")}</p>',
        unsafe_allow_html=True
    )
    st.markdown('---')

    col1, col2, col3, col4 = st.columns(4)

    # 卡片 1：业务策略模拟
    with col1:
        with st.container(border=True, height=220):
            st.markdown(f"### {t('card_strategy_title')}")
            st.caption(t('card_strategy_desc'))
            if st.button(t('card_enter'), key='btn1', use_container_width=True):
                st.session_state.page = 'strategy'
                st.rerun()

    # 卡片 2：模型概览
    with col2:
        with st.container(border=True, height=220):
            st.markdown(f"### {t('card_overview_title')}")
            st.caption(t('card_overview_desc'))
            if st.button(t('card_enter'), key='btn2', use_container_width=True):
                st.session_state.page = 'overview'
                st.rerun()

    # 卡片 3：单笔预测
    with col3:
        with st.container(border=True, height=220):
            st.markdown(f"### {t('card_single_title')}")
            st.caption(t('card_single_desc'))
            if st.button(t('card_enter'), key='btn3', use_container_width=True):
                st.session_state.page = 'single'
                st.rerun()

    # 卡片 4：批量分析
    with col4:
        with st.container(border=True, height=220):
            st.markdown(f"### {t('card_batch_title')}")
            st.caption(t('card_batch_desc'))
            if st.button(t('card_enter'), key='btn4', use_container_width=True):
                st.session_state.page = 'batch'
                st.rerun()

    # 底部信息
    st.markdown('---')
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric(t('home_metric_test_auc'), '72.89%')
    col_b.metric(t('home_metric_recall'), '57.04%')
    col_c.metric(t('home_metric_f1'), '44.47%')
    col_d.metric(t('home_metric_features'), '21')

# ==================== 子页面 ====================

else:
    # 根据 page 状态加载对应页面文件
    page_files = {
        'strategy': '4_业务策略模拟.py',
        'overview': '1_模型概览.py',
        'single':   '2_单笔预测.py',
        'batch':    '3_批量分析.py',
    }

    page_file = page_files.get(st.session_state.page)
    if page_file:
        page_path = os.path.join(BASE_DIR, 'page_modules', page_file)
        with open(page_path, encoding='utf-8') as f:
            code = compile(f.read(), page_path, 'exec')
            exec(code)
