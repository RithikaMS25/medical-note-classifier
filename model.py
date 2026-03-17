import joblib

model = joblib.load("medical_model.pkl")

def predict_note(note):
    return model.predict([note])[0]