import streamlit as st

st.set_page_config(page_title="Стилометр: на кого похож текст?", layout="wide")
st.title("На какого классика похож ваш текст?")
text = st.text_area("Вставьте текст", height=250)
if st.button("Анализировать") and text.strip():
    st.info("TODO: загрузить checkpoints/supcon.pt, вызвать stylo.inference.predict.analyze_text, "
            "показать проценты, heatmap по предложениям и log-odds маркеры.")
