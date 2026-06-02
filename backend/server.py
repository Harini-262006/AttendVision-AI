from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import cv2
import numpy as np
import pandas as pd
import sqlite3
import os
from datetime import datetime

# =========================================================
# APP CONFIG
# =========================================================

app = Flask(__name__)
CORS(app)

# =========================================================
# FOLDERS
# =========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATASET_DIR = os.path.join(
    BASE_DIR,
    "dataset"
)

LOGS_DIR = os.path.join(
    BASE_DIR,
    "logs"
)

ATTENDANCE_DIR = os.path.join(
    BASE_DIR,
    "attendance"
)

TRAINER_DIR = os.path.join(
    BASE_DIR,
    "trainer"
)

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(ATTENDANCE_DIR, exist_ok=True)
os.makedirs(TRAINER_DIR, exist_ok=True)

# =========================================================
# DATABASE
# =========================================================

DB_PATH = os.path.join(
    BASE_DIR,
    "database.db"
)

conn = sqlite3.connect(
    DB_PATH,
    check_same_thread=False
)

cursor = conn.cursor()

# =========================================================
# USERS TABLE
# =========================================================

cursor.execute("""
CREATE TABLE IF NOT EXISTS users (

    id INTEGER PRIMARY KEY AUTOINCREMENT,

    username TEXT UNIQUE,

    password TEXT,

    role TEXT
)
""")

# =========================================================
# STUDENTS TABLE
# =========================================================

cursor.execute("""
CREATE TABLE IF NOT EXISTS students (

    id INTEGER PRIMARY KEY AUTOINCREMENT,

    name TEXT UNIQUE,

    branch TEXT,

    year TEXT
)
""")

# =========================================================
# ATTENDANCE TABLE
# =========================================================

cursor.execute("""
CREATE TABLE IF NOT EXISTS attendance (

    id INTEGER PRIMARY KEY AUTOINCREMENT,

    name TEXT,

    date TEXT,

    time TEXT,

    branch TEXT,

    year TEXT
)
""")

conn.commit()

# =========================================================
# FACE RECOGNITION
# =========================================================

recognizer = cv2.face.LBPHFaceRecognizer_create()

TRAINER_FILE = os.path.join(
    TRAINER_DIR,
    "trainer.yml"
)

NAMES_FILE = os.path.join(
    TRAINER_DIR,
    "names.npy"
)

if os.path.exists(TRAINER_FILE):

    recognizer.read(TRAINER_FILE)

faceCascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# =========================================================
# SIGNUP
# =========================================================

@app.route('/signup', methods=['POST'])
def signup():

    try:

        data = request.get_json()

        username = data.get("username")
        password = data.get("password")
        role = data.get("role")

        if not username or not password:

            return jsonify({
                "status": "fail",
                "message": "Missing Fields"
            })

        cursor.execute(
            "SELECT * FROM users WHERE username=?",
            (username,)
        )

        existing_user = cursor.fetchone()

        if existing_user:

            return jsonify({
                "status": "fail",
                "message": "User Already Exists"
            })

        cursor.execute(
            """
            INSERT INTO users
            (username,password,role)
            VALUES(?,?,?)
            """,
            (username, password, role)
        )

        conn.commit()

        return jsonify({
            "status": "success",
            "message": "Signup Successful"
        })

    except Exception as e:

        return jsonify({
            "status": "fail",
            "error": str(e)
        }), 500

# =========================================================
# LOGIN
# =========================================================

@app.route('/login', methods=['POST'])
def login():

    try:

        data = request.get_json()

        username = data.get("username")
        password = data.get("password")

        cursor.execute(
            """
            SELECT * FROM users
            WHERE username=? AND password=?
            """,
            (username, password)
        )

        user = cursor.fetchone()

        if user:

            return jsonify({
                "status": "success",
                "role": user[3]
            })

        return jsonify({
            "status": "fail",
            "message": "Invalid Credentials"
        })

    except Exception as e:

        return jsonify({
            "status": "fail",
            "error": str(e)
        }), 500

# =========================================================
# REGISTER FACE
# =========================================================

@app.route('/register_face', methods=['POST'])
def register_face():

    try:

        if 'image' not in request.files:

            return jsonify({
                "status": "fail",
                "message": "No Image Found"
            })

        name = request.form.get("name")
        branch = request.form.get("branch")
        year = request.form.get("year")

        if not name or not branch or not year:

            return jsonify({
                "status": "fail",
                "message": "Fill All Student Details"
            })

        file = request.files['image']

        img = cv2.imdecode(
            np.frombuffer(
                file.read(),
                np.uint8
            ),
            1
        )

        if img is None:

            return jsonify({
                "status": "fail",
                "message": "Invalid Image"
            })

        gray = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

        faces = faceCascade.detectMultiScale(
            gray,
            1.3,
            5
        )

        if len(faces) == 0:

            return jsonify({
                "status": "fail",
                "message": "No Face Detected"
            })

        count = len(
            os.listdir(DATASET_DIR)
        )

        for (x, y, w, h) in faces:

            face = gray[
                y:y+h,
                x:x+w
            ]

            image_path = os.path.join(
                DATASET_DIR,
                f"{name}.{count}.jpg"
            )

            cv2.imwrite(
                image_path,
                face
            )

        cursor.execute(
            "SELECT * FROM students WHERE name=?",
            (name,)
        )

        existing_student = cursor.fetchone()

        if not existing_student:

            cursor.execute(
                """
                INSERT INTO students
                (name,branch,year)
                VALUES(?,?,?)
                """,
                (name, branch, year)
            )

            conn.commit()

        return jsonify({
            "status": "success",
            "message": "Face Registered Successfully"
        })

    except Exception as e:

        return jsonify({
            "status": "fail",
            "error": str(e)
        }), 500

# =========================================================
# TRAIN MODEL
# =========================================================

@app.route('/train', methods=['GET'])
def train_model():

    try:

        faces = []
        ids = []
        names = {}

        current_id = 0

        for file in os.listdir(DATASET_DIR):

            path = os.path.join(
                DATASET_DIR,
                file
            )

            img = cv2.imread(
                path,
                cv2.IMREAD_GRAYSCALE
            )

            if img is None:
                continue

            name = file.split('.')[0]

            if name not in names:

                names[name] = current_id
                current_id += 1

            faces.append(img)
            ids.append(names[name])

        if len(faces) == 0:

            return jsonify({
                "status": "fail",
                "message": "No Faces To Train"
            })

        recognizer.train(
            faces,
            np.array(ids)
        )

        recognizer.save(TRAINER_FILE)

        np.save(
            NAMES_FILE,
            names
        )

        return jsonify({
            "status": "success",
            "message": "Training Completed"
        })

    except Exception as e:

        return jsonify({
            "status": "fail",
            "error": str(e)
        }), 500

# =========================================================
# FACE RECOGNITION + AUTO ATTENDANCE
# =========================================================

@app.route('/recognize', methods=['POST'])
def recognize():

    try:

        if not os.path.exists(NAMES_FILE):

            return jsonify([])

        if 'image' not in request.files:

            return jsonify([])

        names = np.load(
            NAMES_FILE,
            allow_pickle=True
        ).item()

        reverse_names = {
            v:k for k,v in names.items()
        }

        file = request.files['image']

        img = cv2.imdecode(
            np.frombuffer(
                file.read(),
                np.uint8
            ),
            1
        )

        if img is None:

            return jsonify([])

        gray = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

        faces = faceCascade.detectMultiScale(
            gray,
            1.3,
            5
        )

        results = []

        for (x, y, w, h) in faces:

            try:

                id_val, confidence = recognizer.predict(
                    gray[y:y+h, x:x+w]
                )

                if confidence < 70:

                    name = reverse_names.get(
                        id_val,
                        "Unknown"
                    )

                else:

                    name = "Unknown"

            except:

                name = "Unknown"
                confidence = 0

            # =================================================
            # SAVE ATTENDANCE
            # =================================================

            if name != "Unknown":

                now = datetime.now()

                date = now.strftime(
                    "%Y-%m-%d"
                )

                time = now.strftime(
                    "%H:%M:%S"
                )

                cursor.execute(
                    """
                    SELECT branch,year
                    FROM students
                    WHERE name=?
                    """,
                    (name,)
                )

                student = cursor.fetchone()

                if student:

                    branch, year = student

                    cursor.execute(
                        """
                        SELECT *
                        FROM attendance
                        WHERE name=? AND date=?
                        """,
                        (name, date)
                    )

                    existing = cursor.fetchone()

                    if not existing:

                        cursor.execute(
                            """
                            INSERT INTO attendance
                            (name,date,time,branch,year)
                            VALUES(?,?,?,?,?)
                            """,
                            (
                                name,
                                date,
                                time,
                                branch,
                                year
                            )
                        )

                        conn.commit()

                        # =====================================
                        # MAIN EXCEL
                        # =====================================

                        df = pd.read_sql_query(
                            """
                            SELECT *
                            FROM attendance
                            ORDER BY id DESC
                            """,
                            conn
                        )

                        main_excel_path = os.path.join(
                            ATTENDANCE_DIR,
                            "attendance.xlsx"
                        )

                        df.to_excel(
                            main_excel_path,
                            index=False
                        )

                        # =====================================
                        # BRANCH + YEAR WISE EXCEL
                        # =====================================

                        branch_year_df = pd.read_sql_query(
                            """
                            SELECT *
                            FROM attendance
                            WHERE branch=? AND year=?
                            ORDER BY id DESC
                            """,
                            conn,
                            params=(branch, year)
                        )

                        branch_year_filename = (
                            f"{branch}_{year}.xlsx"
                        )

                        branch_year_path = os.path.join(
                            ATTENDANCE_DIR,
                            branch_year_filename
                        )

                        branch_year_df.to_excel(
                            branch_year_path,
                            index=False
                        )

                        # =====================================
                        # DATE WISE EXCEL
                        # =====================================

                        date_df = pd.read_sql_query(
                            """
                            SELECT *
                            FROM attendance
                            WHERE date=?
                            ORDER BY id DESC
                            """,
                            conn,
                            params=(date,)
                        )

                        date_filename = (
                            f"{date}.xlsx"
                        )

                        date_path = os.path.join(
                            ATTENDANCE_DIR,
                            date_filename
                        )

                        date_df.to_excel(
                            date_path,
                            index=False
                        )

                        # =====================================
                        # SAVE LOG IMAGE
                        # =====================================

                        image_name = (
                            f"{name}_{time}.jpg"
                        )

                        cv2.imwrite(
                            os.path.join(
                                LOGS_DIR,
                                image_name
                            ),
                            img
                        )

            results.append({

                "name": name,

                "confidence": float(confidence)

            })

        return jsonify(results)

    except Exception as e:

        return jsonify({
            "status": "fail",
            "error": str(e)
        }), 500

# =========================================================
# GET ATTENDANCE
# =========================================================

@app.route('/attendance', methods=['GET'])
def attendance():

    try:

        df = pd.read_sql_query(
            """
            SELECT *
            FROM attendance
            ORDER BY id DESC
            """,
            conn
        )

        return jsonify(
            df.to_dict(
                orient='records'
            )
        )

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500

# =========================================================
# DOWNLOAD MAIN EXCEL
# =========================================================

@app.route('/export', methods=['GET'])
def export_excel():

    try:

        file_path = os.path.join(
            ATTENDANCE_DIR,
            "attendance.xlsx"
        )

        return send_file(
            file_path,
            as_attachment=True
        )

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500

# =========================================================
# VIEW EXCEL
# =========================================================

@app.route('/view_excel', methods=['GET'])
def view_excel():

    try:

        df = pd.read_sql_query(
            """
            SELECT *
            FROM attendance
            ORDER BY id DESC
            """,
            conn
        )

        html_table = df.to_html(
            index=False
        )

        return f"""

        <html>

        <head>

        <title>
        Attendance Records
        </title>

        <style>

        body {{

            font-family: Arial;
            background: #f4f4f4;
            padding: 20px;
        }}

        h1 {{

            text-align: center;
            color: #333;
        }}

        table {{

            width: 100%;
            border-collapse: collapse;
            background: white;
        }}

        th, td {{

            border: 1px solid #ddd;
            padding: 12px;
            text-align: center;
        }}

        th {{

            background: #2563eb;
            color: white;
        }}

        tr:nth-child(even) {{

            background: #f2f2f2;
        }}

        </style>

        </head>

        <body>

        <h1>
        Smart Attendance Records
        </h1>

        {html_table}

        </body>

        </html>

        """

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500

# =========================================================
# HOME
# =========================================================

@app.route('/')
def home():

    return jsonify({
        "message":
        "Smart Attendance Backend Running"
    })

# =========================================================
# RUN SERVER
# =========================================================

if __name__ == '__main__':

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )