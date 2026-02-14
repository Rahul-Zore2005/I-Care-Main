from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import pymysql
import pymysql.cursors
import atexit
import os
import numpy as np
import io
import base64
from PIL import Image

# New Feature Imports
from dotenv import load_dotenv
from groq import Groq
from serpapi import GoogleSearch
from deep_translator import GoogleTranslator

load_dotenv()

# Lazy TensorFlow imports to avoid crashing on startup if TF isn't available in current interpreter
try:
    from tensorflow.keras.models import load_model as tf_load_model
    from tensorflow.keras.preprocessing.image import load_img as tf_load_img, img_to_array as tf_img_to_array
    _tf_import_error = None
except Exception as _e:
    tf_load_model = None
    tf_load_img = None
    tf_img_to_array = None
    _tf_import_error = _e
from functools import wraps
try:
    from inference_sdk import InferenceHTTPClient
    _inference_sdk_available = True
except ImportError:
    InferenceHTTPClient = None
    _inference_sdk_available = False

from color_feature import color_bp

# ---------------- App Setup ----------------
app = Flask(__name__)
app.secret_key = "change_this_secret"

# Configure Groq API
try:
    groq_client = Groq(
        api_key=os.getenv("GROQ_API_KEY"),
    )
except Exception as e:
    print(f"Groq Client Init Error: {e}")
    groq_client = None

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------------- MySQL Configuration (using PyMySQL) ----------------
db = pymysql.connect(
    host="localhost",
    user="root",
    password="Rahul@7866",
    database="icare_db",
    cursorclass=pymysql.cursors.DictCursor,
    autocommit=True
)
cursor = db.cursor()

# Ensure DB connection is closed cleanly on process exit to avoid interpreter-finalization
# warnings/errors (especially on Windows/Python 3.13)
def _close_db_on_exit():
    try:
        try:
            cursor.close()
        except Exception:
            pass
        try:
            db.close()
        except Exception:
            pass
    except Exception:
        # Suppress any shutdown-time errors
        pass

atexit.register(_close_db_on_exit)

# Register blueprints
app.register_blueprint(color_bp)

# ---------------- Eye Disease Model (lazy) ----------------
MODEL_PATH = os.path.join("static", "models", "eye_disease_mobilenetv2_finetuned.h5")
DISEASE_CLASSES = ["Cataract", "Diabetic Retinopathy", "Glaucoma", "Normal"]
eye_disease_model = None

# ---------------- Eye Fatigue Models (lazy) ----------------
EYE_REDNESS_MODEL_PATH = os.path.join("static", "models", "eye_redness_model.keras")
eye_redness_model = None
roboflow_client = None

def ensure_eye_model():
    global eye_disease_model
    if eye_disease_model is not None:
        return True, None
    if tf_load_model is None:
        return False, _tf_import_error or RuntimeError("TensorFlow is not available in this environment")
    if not os.path.exists(MODEL_PATH):
        return False, FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    try:
        eye_disease_model = tf_load_model(MODEL_PATH)
        return True, None
    except Exception as e:
        return False, e

def ensure_fatigue_models():
    global eye_redness_model, roboflow_client
    
    # Load redness model
    if eye_redness_model is None:
        if not os.path.exists(EYE_REDNESS_MODEL_PATH):
            return False, FileNotFoundError(f"Eye redness model not found at {EYE_REDNESS_MODEL_PATH}")
        try:
            import keras
            eye_redness_model = keras.models.load_model(EYE_REDNESS_MODEL_PATH)
        except Exception as e:
            return False, e
    
    # Initialize Roboflow client
    if roboflow_client is None and _inference_sdk_available:
        try:
            roboflow_client = InferenceHTTPClient(
                api_url="https://serverless.roboflow.com",
                api_key="hBljhOwZ15CdLgOj0Kjj"
            )
        except Exception as e:
            print(f"Warning: Could not initialize Roboflow client: {e}")
    
    return True, None

def preprocess_eye_image(image, target_size=(224, 224)):
    """Preprocess image for eye redness model prediction"""
    if image.mode != 'RGB':
        image = image.convert('RGB')
    image = image.resize(target_size)
    img_array = np.array(image)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# ---------------- Login Required Decorator ----------------
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not session.get("user_id"):
            flash("Please login to access this feature.", "warning")
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated_function

# ---------------- Home ----------------
@app.route('/')
def home():
    username = session.get('username')
    first_initial = username[0].upper() if username else None
    return render_template('home.html', username=username, first_initial=first_initial)

# ---------------- Eye Disease Detection ----------------
@app.route("/detection", methods=["GET", "POST"])
@login_required
def detection():
    prediction = None
    uploaded_file_path = None
    disease_description = None

    DISEASE_INFO = {
        "Cataract": "Cataract causes clouding of the eye lens. Consult an ophthalmologist for diagnosis and treatment options.",
        "Diabetic Retinopathy": "This is a diabetes-related eye condition that can damage the retina. Early treatment is crucial.",
        "Glaucoma": "Glaucoma can cause damage to the optic nerve. See an eye specialist for tests and treatment.",
        "Normal": "Your eyes appear normal. Regular check-ups are recommended to maintain eye health."
    }

    if request.method == "POST":
        if "image" not in request.files or request.files["image"].filename == "":
            flash("No file selected", "danger")
            return redirect(request.url)

        file = request.files["image"]
        filename = secure_filename(file.filename)
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        uploaded_file_path = f"uploads/{filename}"

        # Ensure TensorFlow and model are available
        ok, err = ensure_eye_model()
        if not ok:
            flash("Eye disease model isn't available in the current Python environment. Please run the app using the provided start script or a compatible virtual environment.", "danger")
            # Optional: include error details for developers
            flash(str(err), "warning")
            return redirect(request.url)

        img = tf_load_img(filepath, target_size=(224, 224))
        img_array = tf_img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        preds = eye_disease_model.predict(img_array)[0]

        top_indices = preds.argsort()[-2:][::-1]
        top_classes = [DISEASE_CLASSES[i] for i in top_indices]

        if top_classes[0] == "Normal":
            prediction = "Normal"
            disease_description = DISEASE_INFO["Normal"]
        else:
            prediction = f"{top_classes[0]} / {top_classes[1]}"
            disease_description = (
                f"<strong>{top_classes[0]}:</strong> {DISEASE_INFO[top_classes[0]]}<br>"
                f"<strong>{top_classes[1]}:</strong> {DISEASE_INFO[top_classes[1]]}"
            )
        # Store in session then redirect (PRG pattern)
        session['eye_pred'] = {
            'prediction': prediction,
            'uploaded_file': uploaded_file_path,
            'disease_description': disease_description
        }
        return redirect(url_for('detection_result'))

    return render_template(
        "feature_eye_disease.html",
        prediction=None,
        uploaded_file=None,
        disease_description=None
    )

@app.route('/detection/result')
@login_required
def detection_result():
    data = session.get('eye_pred')
    if not data:
        return redirect(url_for('detection'))
    # Optionally pop to avoid re-display on refresh
    # data = session.pop('eye_pred')
    return render_template(
        'feature_eye_disease_result.html',
        **data
    )

# ---------------- Color Blindness ----------------
@app.route('/colorblind')
@login_required
def colorblind():
    return render_template('feature_colorblind.html')

# ---------------- Eye Fatigue ----------------
@app.route('/fatigue')
@login_required
def fatigue():
    return render_template('feature_fatigue.html')

@app.route('/fatigue/predict', methods=['POST'])
@login_required
def fatigue_predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    # Ensure models are loaded
    ok, err = ensure_fatigue_models()
    if not ok:
        return jsonify({'error': f'Model loading failed: {str(err)}'}), 500
    
    try:
        # Read image
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes))
        
        # Get questionnaire data
        questionnaire_data = {
            'burning': request.form.get('burning', 'no'),
            'itching': request.form.get('itching', 'no'),
            'screen_time': request.form.get('screen_time', '0'),
            'contact_lens': request.form.get('contact_lens', 'no'),
            'redness_visible': request.form.get('redness_visible', 'no'),
            'watery_eyes': request.form.get('watery_eyes', 'no'),
            'sensitivity': request.form.get('sensitivity', 'no'),
            'sleep_hours': request.form.get('sleep_hours', '0')
        }
        
        # 1. Redness Detection
        processed_image = preprocess_eye_image(image)
        prediction = eye_redness_model.predict(processed_image, verbose=0)
        
        if prediction.shape[1] == 1:
            redness_score = float(prediction[0][0]) * 100
            normal_score = 100 - redness_score
        else:
            redness_score = float(prediction[0][1]) * 100
            normal_score = float(prediction[0][0]) * 100
        
        # 2. Fatigue Detection (Roboflow)
        temp_path = os.path.join(UPLOAD_FOLDER, 'temp_fatigue_image.jpg')
        if image.mode == 'RGBA':
            rgb_image = Image.new('RGB', image.size, (255, 255, 255))
            rgb_image.paste(image, mask=image.split()[3])
            rgb_image.save(temp_path)
        elif image.mode != 'RGB':
            image.convert('RGB').save(temp_path)
        else:
            image.save(temp_path)
        
        fatigue_score = 0
        fatigue_status = "Normal"
        
        if roboflow_client:
            try:
                FATIGUE_MODEL = "eyes-bhltc/1"
                fatigue_result = roboflow_client.infer(temp_path, model_id=FATIGUE_MODEL)
                
                if isinstance(fatigue_result, dict):
                    predictions = fatigue_result.get('predictions', {})
                    
                    if isinstance(predictions, dict):
                        normal_confidence = predictions.get('normal', {}).get('confidence', 0) if isinstance(predictions.get('normal'), dict) else 0
                        red_eyes_confidence = predictions.get('red_eyes', {}).get('confidence', 0) if isinstance(predictions.get('red_eyes'), dict) else 0
                        tired_confidence = predictions.get('tired', {}).get('confidence', 0) if isinstance(predictions.get('tired'), dict) else 0
                        fatigue_confidence_val = predictions.get('fatigue', {}).get('confidence', 0) if isinstance(predictions.get('fatigue'), dict) else 0
                        
                        fatigue_score = max(red_eyes_confidence, tired_confidence, fatigue_confidence_val) * 100
                        
                        if fatigue_score > 50:
                            fatigue_status = "Fatigued"
                    elif isinstance(predictions, list) and len(predictions) > 0:
                        fatigue_pred = max(predictions, key=lambda x: x.get('confidence', 0) if isinstance(x, dict) else 0)
                        if isinstance(fatigue_pred, dict):
                            fatigue_class = fatigue_pred.get('class', 'normal').lower()
                            fatigue_confidence = fatigue_pred.get('confidence', 0) * 100
                            
                            if 'fatigue' in fatigue_class or 'tired' in fatigue_class or 'red' in fatigue_class:
                                fatigue_score = fatigue_confidence
                                fatigue_status = "Fatigued"
            except Exception as e:
                print(f"Fatigue detection error: {str(e)}")
        
        # 3. Dryness Detection (Roboflow)
        dryness_score = 0
        dryness_status = "Normal"
        
        if roboflow_client:
            try:
                DRYNESS_MODEL = "dry-eye-prediction/3"
                dryness_result = roboflow_client.infer(temp_path, model_id=DRYNESS_MODEL)
                
                if isinstance(dryness_result, dict) and 'predictions' in dryness_result and len(dryness_result['predictions']) > 0:
                    dryness_pred = max(dryness_result['predictions'], key=lambda x: x.get('confidence', 0))
                    dryness_class = dryness_pred.get('class', 'normal').lower()
                    dryness_confidence = dryness_pred.get('confidence', 0) * 100
                    
                    if 'dry' in dryness_class:
                        dryness_score = dryness_confidence
                        dryness_status = "Dry"
            except Exception as e:
                print(f"Dryness detection error: {str(e)}")
        
        # Clean up temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)
        
        # Generate diagnosis
        diagnosis = generate_fatigue_diagnosis(
            redness_score, fatigue_score, dryness_score, questionnaire_data
        )
        
        # Convert image to base64
        buffered = io.BytesIO(image_bytes)
        img_str = base64.b64encode(buffered.getvalue()).decode()
        
        return jsonify({
            'redness_score': round(redness_score, 2),
            'normal_score': round(normal_score, 2),
            'fatigue_score': round(fatigue_score, 2),
            'fatigue_status': fatigue_status,
            'dryness_score': round(dryness_score, 2),
            'dryness_status': dryness_status,
            'diagnosis': diagnosis,
            'image': f'data:image/jpeg;base64,{img_str}'
        })
    
    except Exception as e:
        return jsonify({'error': f'Error processing image: {str(e)}'}), 500

def generate_fatigue_diagnosis(redness_score, fatigue_score, dryness_score, questionnaire):
    """Generate comprehensive diagnosis and recommendations"""
    
    overall_score = (100 - redness_score + 100 - fatigue_score + 100 - dryness_score) / 3
    
    conditions = []
    severity_notes = []
    
    if redness_score > 70:
        conditions.append("Eye Redness (High Confidence)")
        severity_notes.append(f"High probability of redness detected ({redness_score:.1f}% confidence)")
    elif redness_score > 50:
        conditions.append("Eye Redness (Moderate Confidence)")
        severity_notes.append(f"Moderate probability of redness detected ({redness_score:.1f}% confidence)")
    
    if fatigue_score > 70:
        conditions.append("Eye Fatigue (High Confidence)")
        severity_notes.append(f"High probability of fatigue detected ({fatigue_score:.1f}% confidence)")
    elif fatigue_score > 50:
        conditions.append("Eye Fatigue (Moderate Confidence)")
        severity_notes.append(f"Moderate probability of fatigue detected ({fatigue_score:.1f}% confidence)")
    
    if dryness_score > 70:
        conditions.append("Dry Eyes (High Confidence)")
        severity_notes.append(f"High probability of dryness detected ({dryness_score:.1f}% confidence)")
    elif dryness_score > 50:
        conditions.append("Dry Eyes (Moderate Confidence)")
        severity_notes.append(f"Moderate probability of dryness detected ({dryness_score:.1f}% confidence)")
    
    if overall_score >= 80:
        status = "Healthy"
        severity = "low"
    elif overall_score >= 60:
        status = "Mild Concerns"
        severity = "moderate"
    else:
        status = "Attention Needed"
        severity = "high"
    
    findings = []
    findings.extend(severity_notes)
    
    if questionnaire['burning'] == 'yes':
        findings.append("Reported burning sensation (symptomatic)")
    if questionnaire['itching'] == 'yes':
        findings.append("Reported itching discomfort (symptomatic)")
    if questionnaire['watery_eyes'] == 'yes':
        findings.append("Excessive tearing reported (symptomatic)")
    if questionnaire['sensitivity'] == 'yes':
        findings.append("Light sensitivity present (symptomatic)")
    
    if len(conditions) > 0:
        findings.insert(0, "⚕️ Note: Scores indicate detection confidence, not clinical severity. Professional examination required for accurate severity assessment.")
    
    recommendations = []
    
    if len(conditions) > 0:
        recommendations.insert(0, "⚠️ IMPORTANT: Consult an eye care professional for clinical examination and severity assessment")
    
    screen_time = int(questionnaire.get('screen_time', 0))
    if screen_time > 6 or fatigue_score > 50:
        recommendations.append("Follow the 20-20-20 rule: Every 20 minutes, look at something 20 feet away for 20 seconds")
        recommendations.append("Consider blue light filtering glasses or screen filters")
    
    sleep_hours = int(questionnaire.get('sleep_hours', 0))
    if sleep_hours < 7 or fatigue_score > 50:
        recommendations.append("Aim for 7-9 hours of quality sleep per night")
        recommendations.append("Maintain a consistent sleep schedule")
    
    if dryness_score > 50 or questionnaire['burning'] == 'yes':
        recommendations.append("Use preservative-free artificial tears 3-4 times daily")
        recommendations.append("Increase humidity in your environment (use a humidifier)")
        recommendations.append("Stay well-hydrated (drink 8-10 glasses of water daily)")
    
    if questionnaire['contact_lens'] == 'yes':
        recommendations.append("Reduce contact lens wearing time; give eyes a break with glasses")
        recommendations.append("Ensure proper contact lens hygiene and replacement schedule")
    
    if redness_score > 50:
        recommendations.append("Apply cool compresses to closed eyes for 10 minutes")
        recommendations.append("Avoid rubbing your eyes")
        recommendations.append("Remove potential irritants (smoke, allergens)")
    
    recommendations.extend([
        "Maintain a diet rich in Omega-3 fatty acids (fish, flaxseeds, walnuts)",
        "Ensure proper lighting when reading or working",
        "Take regular breaks from screen time and close-up work"
    ])
    
    consultation_needed = len(conditions) > 0
    if overall_score < 50 or len(conditions) >= 2:
        consultation_needed = True
        recommendations.insert(0, "🚨 URGENT: Multiple conditions detected - seek immediate professional eye care")
    
    return {
        'status': status,
        'severity': severity,
        'overall_score': round(overall_score, 1),
        'conditions': conditions,
        'findings': findings,
        'recommendations': recommendations,
        'consultation_needed': consultation_needed,
        'medical_note': 'This AI screening tool provides detection confidence scores, not clinical severity measurements. Only a licensed eye care professional can accurately diagnose and assess the severity of eye conditions through comprehensive examination.'
    }

# ---------------- Recommendations / Chatbot ----------------
@app.route('/recommendations')
@login_required
def recommendations():
    return render_template('feature_recommend.html')

@app.route('/chat', methods=['POST'])
def chat():
    if not groq_client:
        return jsonify({'error': 'Groq client not initialized (Missing API Key?)'}), 500

    data = request.json
    user_message = data.get('message')
    target_language = data.get('language', 'en')
    
    if not user_message:
        return jsonify({'error': 'No message provided'}), 400

    try:
        chat_completion = groq_client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": "You are an eye-care assistant. You give general advice only. You are NOT a doctor. You must ALWAYS include a disclaimer: 'This chatbot does not provide medical diagnosis.' at the end of your response. If symptoms seem serious, suggest visiting an eye specialist."
                },
                {
                    "role": "user",
                    "content": user_message,
                }
            ],
            model="llama-3.3-70b-versatile",
        )
        bot_reply = chat_completion.choices[0].message.content
        
        # Translate response if target language is not English
        if target_language != 'en':
            try:
                bot_reply = GoogleTranslator(source='auto', target=target_language).translate(bot_reply)
            except Exception as trans_e:
                print(f"Translation Error: {trans_e}")
                # Fallback to English but append a note? Or just leave it as is.
                pass
        
        # Check for trigger phrases to suggest finding a clinic
        trigger_phrases = ["consult an eye specialist", "find a nearby clinic", "see a doctor", "visit an eye specialist", "ophthalmologist"]
        should_search = any(phrase in bot_reply.lower() for phrase in trigger_phrases)

        return jsonify({'response': bot_reply, 'should_search': should_search})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/search_clinics', methods=['POST'])
def search_clinics():
    location = request.json.get('Mumbai, Maharashtra, India')  # Can be "City, State" or "lat,long"
    if not location:
        return jsonify({'error': 'No location provided'}), 400

    try:
        # Use SerpAPI to find eye specialists nearby
        params = {
            "engine": "google_local",
            "q": "eye specialist",
            "location": location,
            "google_domain": "google.com",
            "hl": "en",
            "gl": "in",
            "api_key": os.getenv("SERPAPI_KEY")
        }
        
        search = GoogleSearch(params)
        results = search.get_dict()
        local_results = results.get("local_results", [])
        
        clinics = []
        for result in local_results:
            clinics.append({
                "name": result.get("title"),
                "address": result.get("address"),
                "rating": result.get("rating"),
                "latitude": result.get("gps_coordinates", {}).get("latitude"),
                "longitude": result.get("gps_coordinates", {}).get("longitude")
            })
            
        return jsonify({'clinics': clinics})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ---------------- Report ----------------
@app.route('/report')
@login_required
def report():
    return render_template('feature_report.html')

# ---------------- Signup ----------------
@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = generate_password_hash(request.form['password'])

        try:
            cursor.execute(
                "INSERT INTO users (username, email, password) VALUES (%s, %s, %s)",
                (username, email, password)
            )
            db.commit()
            flash("Signup successful! Please login.", "success")
            return redirect(url_for('login'))
        except pymysql.MySQLError as err:
            flash(f"Error: {err}", "danger")

    return render_template('signup.html')

# ---------------- Login ----------------
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']

        cursor.execute("SELECT * FROM users WHERE email=%s", (email,))
        user = cursor.fetchone()

        if user and check_password_hash(user['password'], password):
            session['user_id'] = user['id']
            session['username'] = user['username']
            flash("Login successful!", "success")
            return redirect(url_for('home'))
        else:
            flash("Invalid credentials", "danger")

    return render_template('login.html')

# ---------------- Logout ----------------
@app.route('/logout')
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for('home'))

# ---------------- About Us ----------------
@app.route('/aboutus')
def aboutus():
    return render_template('aboutus.html')

# ---------------- Run App ----------------
if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
