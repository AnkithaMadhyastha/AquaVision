
# app.py - AquaVision AI Fish Analyzer
from flask import Flask, request, render_template, Response
import numpy as np
from tensorflow.keras.models import load_model as keras_load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.layers import DepthwiseConv2D
import tensorflow.keras.utils as keras_utils
import os
from database import init_db, save_prediction, get_all_predictions
from species_info import get_species_info
from disease_info import load_disease_descriptions
from weasyprint import HTML, CSS

# Initialize Flask app
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load species and disease info
SPECIES_INFO = get_species_info()
DISEASE_INFO = load_disease_descriptions()

# Model paths
DISEASE_MODEL_PATH = 'models/final_disease_model_clean.h5'
SPECIES_MODEL_PATH = 'models/species_classifier (1).h5'
CLASS_INDICES_PATH = 'models/class_indices.npy'
SPECIES_INDICES_PATH = 'models/species_indices (1).npy'

# Fix for DepthwiseConv2D 'groups' issue
class FixedDepthwiseConv2D(DepthwiseConv2D):
    def __init__(self, *args, groups=None, **kwargs):
        super().__init__(*args, **kwargs)

def load_model_safe(model_path):
    """Load Keras model safely with custom objects."""
    with keras_utils.custom_object_scope({'DepthwiseConv2D': FixedDepthwiseConv2D}):
        return keras_load_model(model_path)

# Load models and class indices
print("🧠 Loading models and class labels...")
try:
    disease_model = load_model_safe(DISEASE_MODEL_PATH)
    species_model = load_model_safe(SPECIES_MODEL_PATH)
    print("✅ Models loaded successfully!")

    class_indices = np.load(CLASS_INDICES_PATH, allow_pickle=True).item()
    species_indices = np.load(SPECIES_INDICES_PATH, allow_pickle=True).item()
    print("✅ Class labels loaded!")

except Exception as e:
    print(f"💥 Failed to load model or labels: {e}")
    raise

# Initialize database
init_db()

def predict_image(img_path, model, class_indices):
    """Predict class of an image."""
    try:
        img = image.load_img(img_path, target_size=(224, 224))
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        prediction = model.predict(img_array, verbose=0)
        confidence = float(np.max(prediction))
        predicted_class_index = np.argmax(prediction, axis=1)[0]
        index_to_class = {v: k for k, v in class_indices.items()}
        predicted_class = index_to_class.get(predicted_class_index, "Unknown")
        return {"class": predicted_class, "confidence": confidence}
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        return {"class": "Error", "confidence": 0.0}

# === FISH VALIDATION (No external file needed) ===

# === FISH VALIDATION ===
def is_valid_fish_image(filepath):
    """
    Uses species model to check if image is likely a fish.
    If confidence > 0.4 and class is not "Unknown", accept it.
    """
    try:
        result = predict_image(filepath, species_model, species_indices)
        if result["confidence"] > 0.5 and result["class"] != "Unknown" and result["class"] != "Error":
            return True, result["class"]
        return False, result["class"]
    except Exception as e:
        print(f"❌ Fish validation error: {e}")
        return False, None
# === ROUTES ===

@app.route('/')
@app.route('/home')
def home():
    return render_template('home.html', SPECIES_INFO=SPECIES_INFO, DISEASE_INFO=DISEASE_INFO)

@app.route('/about')
def about():
    return render_template('about.html', SPECIES_INFO=SPECIES_INFO, DISEASE_INFO=DISEASE_INFO)

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    result = None
    uploaded_image = None

    if request.method == 'POST':
        if 'image' not in request.files:
            return render_template('upload.html', error="No file selected", result=None, uploaded_image=None,
                                 SPECIES_INFO=SPECIES_INFO, DISEASE_INFO=DISEASE_INFO)

        file = request.files['image']
        if file.filename == '':
            return render_template('upload.html', error="No file selected", result=None, uploaded_image=None,
                                 SPECIES_INFO=SPECIES_INFO, DISEASE_INFO=DISEASE_INFO)

        # Save file
        filename = file.filename
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        uploaded_image = '/' + filepath.replace('\\', '/')

        # ✅ Step 1: Get which task was selected
        task = request.form.get('task', 'disease')  # 'species' or 'disease'

        # ✅ Step 2: Is this a valid fish?
        is_valid, detected_class = is_valid_fish_image(filepath)
        if not is_valid:
            result = {"error": "❌ Invalid image. Please upload a real fish image."}
            return render_template('upload.html', result=result, uploaded_image=uploaded_image,
                                 SPECIES_INFO=SPECIES_INFO, DISEASE_INFO=DISEASE_INFO)

        # ✅ Step 3: Predict species and disease
        try:
            species_result = predict_image(filepath, species_model, species_indices)
            disease_result = predict_image(filepath, disease_model, class_indices)

            result = {
                "species": species_result,
                "disease": disease_result
            }

            # ✅ Step 4: Save to history with task
            save_prediction(
                image_path=uploaded_image,
                species=species_result["class"],
                disease=disease_result["class"],
                confidence_species=species_result["confidence"],
                confidence_disease=disease_result["confidence"],
                # task=task  # ✅ Save which task was performed
            )

        except Exception as e:
            print(f"❌ Prediction error: {e}")
            result = {"error": "Failed to analyze image."}

    # ✅ Always pass SPECIES_INFO, DISEASE_INFO, and result to template
    return render_template(
        'upload.html',
        result=result,
        uploaded_image=uploaded_image,
        SPECIES_INFO=SPECIES_INFO,
        DISEASE_INFO=DISEASE_INFO
    )

@app.route('/history')
def history():
    predictions = get_all_predictions()
    return render_template('history.html', predictions=predictions,
                         SPECIES_INFO=SPECIES_INFO, DISEASE_INFO=DISEASE_INFO)

@app.route('/contact', methods=['GET', 'POST'])
def contact():
    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        message = request.form.get('message')
        print(f"📩 Message from {name} ({email}): {message}")
        return render_template('contact.html', success=True,
                             SPECIES_INFO=SPECIES_INFO, DISEASE_INFO=DISEASE_INFO)
    return render_template('contact.html',
                         SPECIES_INFO=SPECIES_INFO, DISEASE_INFO=DISEASE_INFO)

# === PDF GENERATION ===
try:
    from weasyprint import HTML


    @app.route('/download_pdf')
    def download_pdf():
        result_type = request.args.get('result')  # 'species' or 'disease'
        name = request.args.get('name')

        if result_type == 'species' and name in SPECIES_INFO:
            data = SPECIES_INFO[name]
            html_content = f"""
            <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <style>
                body {{ font-family: 'Segoe UI', Arial, sans-serif; line-height: 1.6; color: #333; }}
                .header {{ text-align: center; border-bottom: 3px solid #0077cc; padding-bottom: 10px; margin-bottom: 20px; }}
                .header h1 {{ color: #0077cc; margin: 0; font-size: 24px; }}
                .header p {{ margin: 5px 0; color: #555; }}
                .footer {{ margin-top: 40px; text-align: center; font-size: 12px; color: #777; }}
                .section {{ margin: 20px 0; }}
                strong {{ color: #0055aa; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>🌊 AQUAVISION AI FISH ANALYZER</h1>
                <p><strong>Species Identification Report</strong></p>
            </div>
            <h1>🐟 {data['Common Name']}</h1>
            <p><strong>Scientific Name:</strong> {data['Scientific Name']}</p>
            <p><strong>Family:</strong> {data['Family']}</p>
            <p><strong>Description:</strong> {data['Description']}</p>
            </body>
            </html>
            """
        elif result_type == 'disease' and name in DISEASE_INFO:
            data = DISEASE_INFO[name]
            html_content = f"""
            
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <style>
                body {{ font-family: 'Segoe UI', Arial, sans-serif; line-height: 1.6; color: #333; }}
                .header {{ text-align: center; border-bottom: 3px solid #d9534f; padding-bottom: 10px; margin-bottom: 20px; }}
                .header h1 {{ color: #d9534f; margin: 0; font-size: 24px; }}
                .header p {{ margin: 5px 0; color: #555; }}
                .footer {{ margin-top: 40px; text-align: center; font-size: 12px; color: #777; }}
                .section {{ margin: 20px 0; }}
                strong {{ color: #c0392b; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>🦠 AQUAVISION AI FISH ANALYZER</h1>
                <p><strong>Disease Diagnosis Report</strong></p>
            </div>

            <h1>🦠 {name}</h1>
            <p><strong>Description:</strong> {data['Description']}</p>
            # <p><strong>Symptoms:</strong> {data['Symptoms']}</p>
            # <p><strong>Precautions:</strong> {data['Precautions']}</p>
            </body>
            </html>
            """
        else:
            return "<h1>Not Found</h1>", 404

        pdf = HTML(string=html_content).write_pdf()
        return Response(
            pdf,
            mimetype='application/pdf',
            headers={'Content-Disposition': f'attachment;filename={name}.pdf'}
        )

except Exception as e:
    print(f"⚠️ WeasyPrint not available: {e}")
    # Fallback route if weasyprint fails
    @app.route('/download_pdf')
    def download_pdf():
        return "<h1>PDF generation not available. Install WeasyPrint with MSYS2.</h1>", 500
# @app.route('/download_pdf')
# def download_pdf():
#     result_type = request.args.get('result')  # 'species' or 'disease'
#     name = request.args.get('name')
#
#     if result_type == 'species' and name in SPECIES_INFO:
#         data = SPECIES_INFO[name]
#         html_content = f"""
#         <!DOCTYPE html>
#         <html>
#         <head>
#             <meta charset="UTF-8">
#             <style>
#                 body {{ font-family: 'Segoe UI', Arial, sans-serif; line-height: 1.6; color: #333; }}
#                 .header {{ text-align: center; border-bottom: 3px solid #0077cc; padding-bottom: 10px; margin-bottom: 20px; }}
#                 .header h1 {{ color: #0077cc; margin: 0; font-size: 24px; }}
#                 .header p {{ margin: 5px 0; color: #555; }}
#                 .footer {{ margin-top: 40px; text-align: center; font-size: 12px; color: #777; }}
#                 .section {{ margin: 20px 0; }}
#                 strong {{ color: #0055aa; }}
#             </style>
#         </head>
#         <body>
#             <div class="header">
#                 <h1>🌊 AQUAVISION AI FISH ANALYZER</h1>
#                 <p><strong>Species Identification Report</strong></p>
#             </div>
#
#             <h2 style="color: #0077cc;">🐟 {data['Common Name']}</h2>
#             <div class="section">
#                 <p><strong>Scientific Name:</strong> {data['Scientific Name']}</p>
#                 <p><strong>Family:</strong> {data['Family']}</p>
#             </div>
#
#             <div class="section">
#                 <h3>Description</h3>
#                 <p>{data['Description']}</p>
#             </div>
#
#             <div class="section">
#                 <h3>Habitat</h3>
#                 <p>{data.get('Habitat', 'Freshwater rivers, lakes, and ponds across South/Southeast Asia.')}</p>
#             </div>
#
#             <div class="section">
#                 <h3>Diet</h3>
#                 <p>{data.get('Diet', 'Omnivorous – consumes algae, insects, plant matter, and detritus.')}</p>
#             </div>
#
#             <div class="section">
#                 <h3>Aquaculture Importance</h3>
#                 <p>{data.get('Aquaculture', 'Valued in small-scale farming due to hardiness and fast growth. Often cultured in polyculture with Rohu and Catla.')}</p>
#             </div>
#
#             <div class="section">
#                 <h3>Why This Matters</h3>
#                 <p>{data.get('Importance', 'Small indigenous fish species like barbs are rich in nutrients and support food security in rural areas.')}</p>
#             </div>
#
#             <div class="section">
#                 <h3>References</h3>
#                 <ul>
#                     <li>FAO Fisheries: <a href="https://www.fao.org/fishery">https://www.fao.org/fishery</a></li>
#                     <li>FishBase: <a href="https://www.fishbase.org">https://www.fishbase.org</a></li>
#                     <li>ICAR - NBFGR: <a href="https://www.nbfgr.ac.in">https://www.nbfgr.ac.in</a></li>
#                 </ul>
#             </div>
#
#             <div class="footer">
#                 Generated by AquaVision | AI-Powered Aquaculture Assistant | © 2025
#             </div>
#         </body>
#         </html>
#         """
#     elif result_type == 'disease' and name in DISEASE_INFO:
#         data = DISEASE_INFO[name]
#         html_content = f"""
#         <!DOCTYPE html>
#         <html>
#         <head>
#             <meta charset="UTF-8">
#             <style>
#                 body {{ font-family: 'Segoe UI', Arial, sans-serif; line-height: 1.6; color: #333; }}
#                 .header {{ text-align: center; border-bottom: 3px solid #d9534f; padding-bottom: 10px; margin-bottom: 20px; }}
#                 .header h1 {{ color: #d9534f; margin: 0; font-size: 24px; }}
#                 .header p {{ margin: 5px 0; color: #555; }}
#                 .footer {{ margin-top: 40px; text-align: center; font-size: 12px; color: #777; }}
#                 .section {{ margin: 20px 0; }}
#                 strong {{ color: #c0392b; }}
#             </style>
#         </head>
#         <body>
#             <div class="header">
#                 <h1>🦠 AQUAVISION AI FISH ANALYZER</h1>
#                 <p><strong>Disease Diagnosis Report</strong></p>
#             </div>
#
#             <h2 style="color: #d9534f;">{name}</h2>
#             <div class="section">
#                 <h3>Description</h3>
#                 <p>{data['Description']}</p>
#             </div>
#
#             <div class="section">
#                 <h3>Symptoms</h3>
#                 <p>{data['Symptoms']}</p>
#             </div>
#
#             <div class="section">
#                 <h3>Precautions & Treatment</h3>
#                 <p>{data['Precautions']}</p>
#             </div>
#
#             <div class="section">
#                 <h3>Recommended Actions</h3>
#                 <ol>
#                     <li>Isolate infected fish immediately.</li>
#                     <li>Test water quality (pH, ammonia, oxygen).</li>
#                     <li>Apply recommended treatment under expert guidance.</li>
#                     <li>Disinfect equipment and nets.</li>
#                 </ol>
#             </div>
#
#             <div class="section">
#                 <h3>References</h3>
#                 <ul>
#                     <li>FAO Fisheries Health: <a href="https://www.fao.org/fishery/topic/18/en">https://www.fao.org/fishery/topic/18/en</a></li>
#                     <li>OIE Aquatic Animal Health Code: <a href="https://www.oie.int/en/what-we-do/standards/codes-and-manuals/aquatic-code-online-access/">OIE Aquatic Code</a></li>
#                 </ul>
#             </div>
#
#             <div class="footer">
#                 Generated by AquaVision | AI-Powered Aquaculture Assistant | © 2025
#             </div>
#         </body>
#         </html>
#         """
#     else:
#         return "<h1>Not Found</h1>", 404
#
#     pdf = HTML(string=html_content).write_pdf()
#     return Response(
#         pdf,
#         mimetype='application/pdf',
#         headers={'Content-Disposition': f'attachment;filename={name}.pdf'}
#     )
# === Run App ===
if __name__ == '__main__':
    print("🌐 Starting AquaVision Web Server...")
    print("👉 Open http://127.0.0.1:5000 in your browser")
    app.run(debug=True, host='0.0.0.0', port=5001)