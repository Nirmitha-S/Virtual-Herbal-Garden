from flask import Flask, render_template, request, redirect, url_for, session, send_from_directory, jsonify
import firebase_admin
from firebase_admin import credentials, auth
import secrets
import os
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image
from flask import jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import json

# ------------------------
# APP SETUP
# ------------------------
app = Flask(__name__)
app.secret_key = secrets.token_urlsafe(32)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ------------------------
# LOAD MODEL & CSV
# ------------------------
PLANT_MODEL_PATH = "models/plant_model.h5"
plant_model = load_model(PLANT_MODEL_PATH)
plant_df = pd.read_csv("plant_info.csv")


# ------------------------
# PLANT MODEL CLASSES
# ------------------------
DATASET_DIR = "archive/Medicinal plant dataset"
CLASS_NAMES = sorted(os.listdir(DATASET_DIR))
print("CNN Classes Loaded:", CLASS_NAMES)


# ------------------------
# LOAD SPICE MODEL & DATA (CORRECT PATHS)
# ------------------------
SPICE_MODEL_PATH = os.path.join(
    "spice_recommendation", "models", "spice_model.h5"
)

SPICE_CLASSES_PATH = os.path.join(
    "spice_recommendation", "models", "spice_classes.json"
)

SPICE_CSV_PATH = os.path.join(
    "spice_recommendation", "spice_info.csv"
)

# Load spice model
spice_model = load_model(SPICE_MODEL_PATH)

# Load spice classes
with open(SPICE_CLASSES_PATH, "r") as f:
    SPICE_CLASSES = json.load(f)

# Load spice CSV
spice_df = pd.read_csv(SPICE_CSV_PATH)

print("Spice model loaded successfully")
print("Spice classes:", SPICE_CLASSES)


# ------------------------
# FIREBASE
# ------------------------
cred = credentials.Certificate("firebase_credentials.json")
firebase_admin.initialize_app(cred)

# ------------------------
# LOGIN REQUIRED
# ------------------------
def login_required(f):
    from functools import wraps
    @wraps(f)
    def wrap(*args, **kwargs):
        if "user_uid" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return wrap

# ------------------------
# ROUTES
# ------------------------

@app.route("/")
@login_required
def index():
    return render_template("index.html")

@app.route("/identify")
@login_required
def identify():
    return render_template("identify.html")

@app.route("/about")
def about():
    return render_template("about.html")

# ------------------------
# AUTH
# ------------------------

@app.route("/login", methods=["GET","POST"])
def login():
    if request.method=="POST":
        email = request.form["email"]
        password = request.form["password"]
        try:
            user = auth.get_user_by_email(email)
            session["user_uid"] = user.uid
            session["user_display_name"] = user.display_name
            return redirect(url_for("index"))
        except:
            return render_template("login.html", error="Invalid login")
    return render_template("login.html")

@app.route("/signup", methods=["GET","POST"])
def signup():
    if request.method=="POST":
        user = auth.create_user(
            email=request.form["email"],
            password=request.form["password"],
            display_name=request.form["name"]
        )
        session["user_uid"] = user.uid
        return redirect(url_for("index"))
    return render_template("signup.html")

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

@app.route("/forgot-password")
def forgot_password():
    return "Password reset coming soon."

# ------------------------
# IMAGE UPLOAD + CNN
# ------------------------

@app.route("/upload_plant", methods=["POST"])
@login_required
def upload_plant():
    file = request.files["image"]
    if not file or file.filename == "":
        return render_template("identify.html", error="No image uploaded")
    
    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    img = Image.open(path).convert("RGB")
    img = img.resize((224,224))
    img = np.array(img)/255.0
    img = np.expand_dims(img, axis=0)
    
    pred = plant_model.predict(img)
    confidence = float(np.max(pred))
    class_id = int(np.argmax(pred))

    print("Plant prediction confidence:", confidence)
    print("Predicted class index:", class_id)

    MIN_PLANT_CONFIDENCE = 0.30  # 75%

    if confidence < MIN_PLANT_CONFIDENCE:
        return render_template(
        "identify.html",
        error=f"Low confidence ({round(confidence*100,2)}%). Please upload a clear plant image."
    )

    plant_name = CLASS_NAMES[class_id]
    session["last_plant"] = plant_name

        # normalize plant names
    plant_df["plant_name"] = plant_df["plant_name"].str.lower().str.strip()
    plant_name = plant_name.lower().strip()

    row = plant_df[plant_df["plant_name"] == plant_name]

    if row.empty:
        return render_template(
            "identify.html",
            error="Plant info not found in database"
        )

    info = row.iloc[0]

    return render_template(
        "identify.html",
        plant=info["plant_name"],
        uses=info["uses"],
        benefits=info["benefits"],
        properties=info["properties"],
        cultivation=info["cultivation_steps"],
        diseases=info["specific_diseases"],
        image_path="/uploads/" + file.filename,
        confidence=round(confidence * 100, 2)
    )

@app.route("/search", methods=["POST"])
@login_required
def search():
    plant_name = request.form.get("plant_name", "").strip().lower()

    if not plant_name:
        return {"error": "No plant name provided"}, 400

    row = plant_df[
        plant_df["plant Name"].str.lower() == plant_name
    ]

    if row.empty:
        return {
            "plant_info": f"<p>No information found for <b>{plant_name}</b></p>"
        }

    info = row.iloc[0]

    return {
        "plant_info": f"""
            <h3>{info['plant Name']}</h3>
            <p><b>Benefits:</b> {info['benefits']}</p>
            <p><b>Uses:</b> {info['uses']}</p>
            <p><b>Properties:</b> {info['properties']}</p>
        """
    }








@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

# ------------------------
# QUIZ
# ------------------------

@app.route("/plant_quiz")
def plant_quiz():
    return {
        "question": "Which plant is known as the Queen of Herbs?",
        "options": {"A":"Neem","B":"Tulsi","C":"Aloe","D":"Turmeric"},
        "correct_answer":"B",
        "explanation":"Tulsi has powerful medicinal value"
    }


# ------------------------
# PLANT OF THE DAY
# ------------------------
@app.route("/plant_of_the_day")
def plant_of_the_day():

    if "last_plant" not in session:
        return {"error": "No plant identified yet"}, 400

    plant_name = session["last_plant"]

    row = plant_df[plant_df["plant Name"].str.lower() == plant_name.lower()]
    

    if row.empty:
        return {"error": "Plant not found"}, 404

    return {
        "plant": plant_name,
        "uses": row.iloc[0]["uses"],   # ✅ lowercase
        "image_url": url_for("static", filename="plants/" + row.iloc[0]["Image"])
    }




# -----------------------
@app.route('/generate_story', methods=['POST'])
def generate_story():
    data = request.get_json()
    plant = data.get('plant_name', '').capitalize()

    if not plant:
        return jsonify({'error': 'Plant name required'}), 400

    story = f"""
    {plant} has been used in traditional medicine for centuries.
    In Ayurveda, it is known for its healing and protective properties.
    Ancient practitioners believed {plant} balanced the body and mind.
    """

    return jsonify({
        'title': f'The Story of {plant}',
        'story': story
    })
# vvvvvvvvvv
@app.route("/advanced_search", methods=["GET"])
def advanced_search():
    disease = request.args.get("disease", "").strip()

    if not disease:
        return jsonify({"error": "Disease is required"}), 400

    results = plant_df[
        plant_df["uses"].str.contains(disease, case=False, na=False)
    ]

    if results.empty:
        return jsonify([])

    data = []
    for _, row in results.iterrows():
        data.append({
            "plant": row["plant Name"],
            "uses": row["uses"],
            "benefits": row["benefits"],
            "properties": row["properties"]
        })

    return jsonify(data)

# -
@app.route("/disease", methods=["GET", "POST"])
@login_required
def disease_search():
    if request.method == "POST":
        disease = request.form["disease"].lower()

        # Search disease keyword in 'uses' column
        result = plant_df[
            plant_df["uses"].str.lower().str.contains(disease, na=False)
        ]

        if result.empty:
            return render_template(
                "disease.html",
                error="No medicinal plant found for this disease"
            )

        # FIXED COLUMN NAME HERE
        plants = ", ".join(result["plant_name"].tolist())

        return render_template(
            "disease.html",
            disease=disease.title(),
            plants=plants
        )
    

    return render_template("disease.html")


# RUN
# -------------------
@app.route("/spice")
def spice_page():
    return render_template("spice_identify.html")


def looks_like_spice(filename):
    filename = filename.lower()
    spice_keywords = [
        "clove", "pepper", "bay", "leaf", "asafoetida",
        "ginger", "cinnamon", "cardamom", "fennel", "nutmeg"
    ]

    return any(word in filename for word in spice_keywords)



@app.route("/upload_spice", methods=["POST"])
def upload_spice():
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400

        file = request.files["image"]
        if file.filename == "":
            return jsonify({"error": "No file selected"}), 400

        # 🔴 SIMPLE NON-SPICE BLOCK
        if not looks_like_spice(file.filename):
            return jsonify({
                "error": "Uploaded image does not appear to be a spice. Please upload a spice image only."
            }), 400

        path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(path)

        img = image.load_img(path, target_size=(224, 224))
        img = image.img_to_array(img) / 255.0
        img = np.expand_dims(img, axis=0)

        pred = spice_model.predict(img)
        confidence = float(np.max(pred))
        class_id = int(np.argmax(pred))

        index_to_class = {v: k for k, v in SPICE_CLASSES.items()}
        spice_name = index_to_class.get(class_id, "Unknown")

        def normalize(text):
            return text.lower().replace(" ", "").replace("-", "")

        spice_df["spice_norm"] = spice_df["spice"].apply(normalize)
        spice_name_norm = normalize(spice_name)

        row = spice_df[spice_df["spice_norm"].str.contains(spice_name_norm)]

        if row.empty:
            return jsonify({"error": "Spice detected but info not found"}), 404

        info = row.iloc[0]

        return jsonify({
            "success": True,
            "spice": spice_name,
            "uses": info["uses"],
            "benefits": info["benefits"],
            "disease": info["disease"],
            "frequency": info["frequency"],
            "confidence": round(confidence * 100, 2),
            "image_url": "/uploads/" + file.filename
        })

    except Exception as e:
        print("ERROR:", e)
        return jsonify({"error": "Server error occurred"}), 500







# def normalize(text):
#     return text.lower().replace(" ", "").replace("-", "")

# spice_df["spice_norm"] = spice_df["spice"].apply(normalize)
# spice_name_norm = normalize(spice_name)

# row = spice_df[spice_df["spice_norm"] == spice_name_norm]


# -----

if __name__ == "__main__":
    app.run(debug=True)
