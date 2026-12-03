
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/api/v1/analyze"

st.set_page_config(
    page_title="CPG Analytics Agent",
    page_icon="📊",
    layout="wide"
)

st.title("CPG Analytics Agent")
st.caption("Agentic Pricing & Demand Intelligence")

query = st.text_area(
    "Enter your analytics question",
    placeholder="Example: Forecast demand for BAG SNACKS for 10 weeks",
    height=120
)

if st.button("Analyze", type="primary"):

    if not query.strip():
        st.warning("Please enter an analytics question.")

    else:
        try:
            with st.spinner("Agent is analyzing your query..."):

                response = requests.post(
                    API_URL,
                    json={"query": query},
                    timeout=180
                )

            if response.status_code == 200:

                result = response.json()

                st.success("Analysis completed!")

                st.subheader("Your Query")
                st.write(result["query"])

                st.subheader("Agent Response")
                st.markdown(result["answer"])

            else:
                st.error(
                    f"API Error ({response.status_code}): "
                    f"{response.text}"
                )

        except requests.exceptions.ConnectionError:
            st.error("Unable to connect to FastAPI. Is the API running?")

        except requests.exceptions.Timeout:
            st.error("Request timed out. The agent may need more time.")

        except requests.exceptions.RequestException as e:
            st.error(f"Request failed: {str(e)}")
