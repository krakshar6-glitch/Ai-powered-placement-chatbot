
import streamlit as st
from google import genai

st.set_page_config(page_title="Gemini API Test")

st.title("Gemini API Connection Test")

try:
    client = genai.Client(
        api_key=st.secrets["GEMINI_API_KEY"]
    )

    if st.button("Test Gemini Connection"):

        with st.spinner("Gemini is responding..."):

            response = client.models.generate_content(
                model="gemini-3.1-flash-lite",
                contents="Hello! Introduce yourself as an AI placement assistant."
            )

        st.success("Gemini API connected successfully!")
        st.write(response.text)

except Exception as e:
    st.error(f"Error: {e}")
