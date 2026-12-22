import streamlit as st


def inject_css():
    st.markdown(
        """
        <style>
          .block-container {padding-top: 2rem; max-width: 1100px;}
          [data-testid="stSidebar"] {border-right: 1px solid #E5E7EB;}
          .card {background:#F3F4F8; border-radius:12px; padding:1rem 1.2rem; margin-bottom:.8rem;}
          .source-chip {display:inline-block; background:#E0E7FF; color:#3730A3;
                        border-radius:999px; padding:2px 10px; font-size:.8rem; margin:2px 4px 2px 0;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str = ""):
    st.title(title)
    if subtitle:
        st.caption(subtitle)
    st.divider()
