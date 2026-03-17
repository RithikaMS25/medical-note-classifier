import streamlit as st
from model import predict_note

st.title("Medical Clinical Note Classifier")

st.write("Classify medical notes into Symptoms, Diagnosis, Treatment, or Medication.")

note = st.text_area("Enter Clinical Note")

if st.button("Classify"):

    if note.strip() == "":
        st.warning("Please enter a clinical note")

    else:
        prediction = predict_note(note)

        st.subheader("Prediction")
        st.success(prediction)