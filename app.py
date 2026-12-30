import streamlit as st
from model import load_data, train_and_evaluate

st.set_page_config(page_title="SafeMessage AI", page_icon="🛡️")
st.title("SafeMessage AI")
st.caption("An educational English SMS spam classifier")
st.write("Try a fictional English message. This tool cannot verify whether a message is safe or fraudulent.")
st.caption("Do not enter passwords, personal information, real verification codes or private messages. The app code does not save submitted text.")

@st.cache_resource
def get_model():
    data, _ = load_data()
    model, report = train_and_evaluate(data)
    return model, report

try:
    with st.spinner("Loading the public dataset and training the model..."):
        model, report = get_model()
except Exception:
    st.error("Could not load the public UCI dataset or train the model. Ask the project owner to check deployment logs.")
    st.stop()

example = st.selectbox("Choose a fictional example", ["Write my own sample",
    "Let's meet at the library at 4 pm.","URGENT! You won a free gift card. Claim it now!","lend me some money",
    "Congratulations! You won a free prize. Claim now!"])
message = st.text_area("English message", value="" if example == "Write my own sample" else example,
                       max_chars=500, key="message_" + example)
if st.button("Analyze message", type="primary"):
    if not message.strip():
        st.warning("Enter a fictional English message first.")
    else:
        pred = model.predict([message])[0]
        if pred == "spam":
            st.warning("Model prediction: likely spam")
        else:
            st.info("Model prediction: likely ordinary message (not a safety guarantee)")
        st.caption("A statistical prediction can be wrong. Never rely on this demo for security decisions.")

with st.expander("Model evaluation"):
    st.write("Held-out test set; duplicate messages removed before splitting.")
    st.json(report)
st.caption("Data: Almeida & Hidalgo, SMS Spam Collection (2011), UCI, CC BY 4.0.")
st.markdown("[Dataset source](https://doi.org/10.24432/C5CC84)")
