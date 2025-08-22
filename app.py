from flask import Flask, request, jsonify
import pickle

# Load model + encoders
with open("multioutput_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("input_encoders.pkl", "rb") as f:
    input_encoders = pickle.load(f)

with open("output_encoders.pkl", "rb") as f:
    output_encoders = pickle.load(f)

app = Flask(__name__)

@app.route("/")
def home():
    return {"message": "Swasthavritta Chatbot API is running 🚀"}

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json.get("text", "")
    if not data:
        return jsonify({"error": "No input provided"}), 400

    # Predict using model
    preds = model.predict([data])

    results = {}
    for i, label in enumerate(output_encoders.keys()):
        results[label] = output_encoders[label].inverse_transform(preds[:, i])[0]

    return jsonify({"input": data, "predictions": results})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
