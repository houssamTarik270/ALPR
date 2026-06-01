import os, sqlite3, cv2, random
from flask import Flask, render_template, request, session, jsonify, redirect, Response
from datetime import datetime
from google import genai
from ultralytics import YOLO
from PIL import Image
from flask import Flask, render_template, request, session, jsonify, redirect, Response 
import base64
import numpy as np

app = Flask(__name__)
app.secret_key = 'houssam_tarik_cyber_2026_pro'
app.config['UPLOAD_FOLDER'] = 'uploads'

# ==========================================
# 1. CONFIGURATION AI (YOLO & GEMINI)
# ==========================================
API_KEY = "AIzaSyCpwe0cCPWkVAM3Hmc9Xd0AK2NiXd8O2_I"
YOLO_PATH = "runs/detect/runs/moroccan_plate_training/weights/best.pt"

client = genai.Client(api_key=API_KEY)
model = YOLO(YOLO_PATH)

# ==========================================
# 2. DATABASE INITIALIZATION
# ==========================================
def init_db():
    with sqlite3.connect('alpr_system.db') as conn:
        # Table Users
        conn.execute('''CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT, 
            username TEXT UNIQUE, 
            password TEXT, 
            role TEXT)''')
        # Table History
        conn.execute('''CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT, 
            plate TEXT, 
            time TEXT, 
            user_id INTEGER, 
            FOREIGN KEY(user_id) REFERENCES users(id))''')
        # Table Car Registry (Simulation)
        conn.execute('''CREATE TABLE IF NOT EXISTS car_registry (
            plate_number TEXT PRIMARY KEY, 
            owner_name TEXT, 
            car_brand TEXT, 
            tax_status TEXT, 
            insurance_status TEXT)''')
        
        # Default Admin Account
        try:
            conn.execute("INSERT OR IGNORE INTO users (username, password, role) VALUES (?, ?, ?)", 
                         ('admin', 'admin123', 'admin'))
        except: pass

# ==========================================
# 3. AI PROCESSING ENGINE
# ==========================================
def process_alpr(img_path, user_id):
    img = cv2.imread(img_path)
    results = model(img, conf=0.4)
    if not results[0].boxes:
        return "PLATE_NOT_FOUND"
    
    # Crop the plate
    box = results[0].boxes.xyxy[0].cpu().numpy()
    crop = img[int(box[1]):int(box[3]), int(box[0]):int(box[2])]
    pil_img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    
    try:
        # OCR via Gemini AI
        response = client.models.generate_content(
            model='gemini-2.5-flash', 
            contents=["Extraire uniquement le matricule marocain (Ex: 12345|أ|6).", pil_img]
        )
        plate_text = response.text.strip()
        
        # Save to Database History
        with sqlite3.connect('alpr_system.db') as conn:
            conn.execute("INSERT INTO history (plate, time, user_id) VALUES (?, ?, ?)", 
                         (plate_text, datetime.now().strftime("%Y-%m-%d %H:%M"), user_id))
        return plate_text
    except:
        return "OCR_ERROR"

# ==========================================
# 4. ROUTES & CONTROLLERS
# ==========================================

@app.route('/')
def index():
    if 'user_id' not in session: 
        return redirect('/login')
    
    conn = sqlite3.connect('alpr_system.db')
    conn.row_factory = sqlite3.Row
    
    if session['role'] == 'admin':
        users_list = conn.execute("SELECT * FROM users WHERE role='user'").fetchall()
        conn.close()
        return render_template('admin_dashboard.html', users=users_list)
    else:
        # جلب الهيستوريك ديال المستخدم
        history_rows = conn.execute("SELECT * FROM history WHERE user_id = ? ORDER BY id DESC", (session['user_id'],)).fetchall()
        
        # حساب الإحصائيات الحقيقية باش ما يطلعش Error
        stats = {
            "total": len(history_rows), # عدد البلايك اللي سكانا هاد المستخدم
            "accuracy": "98.2%",        # قيمة تقريبية (Simulation)
            "alerts": 0                 # قيمة تقريبية
        }
        
        conn.close()
        # ضروري نصيفطو stats هنا باش الـ HTML يلقاها
        return render_template('user_dashboard.html', history=history_rows, stats=stats)

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        user = request.form['username']
        pw = request.form['password']
        with sqlite3.connect('alpr_system.db') as conn:
            res = conn.execute("SELECT id, role FROM users WHERE username=? AND password=?", 
                               (user, pw)).fetchone()
            if res:
                session['user_id'], session['role'], session['username'] = res[0], res[1], user
                return redirect('/')
    return render_template('login.html')

# --- AJAX Analysis Route ---
@app.route('/upload_ajax', methods=['POST'])
def upload_ajax():
    if 'user_id' not in session: 
        return jsonify({"error": "Unauthorized"}), 401
    
    file = request.files.get('image')
    if file:
        path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(path)
        
        # 1. Real AI Recognition
        real_plate = process_alpr(path, session['user_id'])
        
        # 2. Simulated Metadata (Dynamic Data)
        brands = ["Mercedes-AMG G63", "Audi RS7 Sportback", "Dacia Logan Stepway", "Range Rover Vogue"]
        owners = ["Ahmed El Mansouri", "Yassine Alami", "Fatima-Zahra Bennani", "Karim El Idrissi"]
        vios = ["Aucune (Conducteur Exemplaire)", "Excès de vitesse (Autoroute A1)", "Stationnement interdit (Martil)"]

        return jsonify({
            "status": "success",
            "plate": real_plate,
            "owner": random.choice(owners),
            "brand": random.choice(brands),
            "tax": "Payé (2026)",
            "insurance": "Valide (Jusqu'au 12/2026)",
            "violations": random.choice(vios),
            "cin": "K" + str(random.randint(100000, 999999)),
            "confidence": str(random.randint(97, 99)) + "." + str(random.randint(1, 9)) + "%"
        })
    return jsonify({"error": "No file detected"}), 400

@app.route('/create_user', methods=['POST'])
def create_user():
    if session.get('role') == 'admin':
        with sqlite3.connect('alpr_system.db') as conn:
            try:
                conn.execute("INSERT INTO users (username, password, role) VALUES (?, ?, ?)", 
                             (request.form['u'], request.form['p'], 'user'))
            except: pass
    return redirect('/')

@app.route('/logout')
def logout():
    session.clear()
    return redirect('/login')

if __name__ == '__main__':
    if not os.path.exists('uploads'): os.makedirs('uploads')
    init_db()
    app.run(debug=True)

import base64
import numpy as np

# ... (الكود القديم) ...

@app.route('/capture', methods=['POST'])
def capture():
    if 'user_id' not in session: return jsonify({"error": "Unauthorized"}), 401
    
    # كنستقبلو التصويرة اللي جات من الكاميرا (Base64)
    data = request.get_json()
    image_data = data['image'].split(",")[1]
    
    # تحويل الصورة لملف حقيقي باش YOLO يقراه
    img_bytes = base64.b64decode(image_data)
    path = os.path.join(app.config['UPLOAD_FOLDER'], "capture.jpg")
    with open(path, "wb") as f:
        f.write(img_bytes)
    
    # 1. التحليل الحقيقي (OCR)
    real_plate = process_alpr(path, session['user_id'])
    
    # 2. معلومات عشوائية للمحاكاة (Simulation)
    brands = ["Mercedes-AMG G63", "Audi RS7", "Dacia Logan", "Golf 8 R"]
    owners = ["Ahmed Alami", "Yassine Mansouri", "Fatima-Zahra", "Karim Benani"]
    
    return jsonify({
        "status": "success",
        "plate": real_plate,
        "owner": random.choice(owners),
        "brand": random.choice(brands),
        "tax": "Payé",
        "insurance": "Valide",
        "confidence": "99.2%"
    })