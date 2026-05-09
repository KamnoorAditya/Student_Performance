from flask import Flask, render_template, request

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score

# =========================================================
# FLASK APP
# =========================================================

app = Flask(__name__)

# =========================================================
# LOAD DATASET
# =========================================================

df = pd.read_csv("dataset/student_performance_dataset.csv")

# =========================================================
# CLEAN COLUMN NAME
# =========================================================

df["Exam_Score"] = df["Past_Exam_Scores"]

# =========================================================
# CREATE PERFORMANCE CATEGORY
# =========================================================

def performance_category(score):

    if score < 50:
        return 0

    elif score < 75:
        return 1

    else:
        return 2

df["Performance"] = df["Exam_Score"].apply(
    performance_category
)

# =========================================================
# FEATURES
# =========================================================

features = [
    "Study_Hours_per_Week",
    "Attendance_Rate",
    "Exam_Score"
]

X = df[features]

y = df["Performance"]

# =========================================================
# SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================================
# SCALE
# =========================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# =========================================================
# MODELS
# =========================================================

log_model = LogisticRegression(max_iter=1000)

rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

# =========================================================
# TRAIN
# =========================================================

log_model.fit(X_train, y_train)

rf_model.fit(X_train, y_train)

# =========================================================
# ACCURACY
# =========================================================

log_acc = round(
    accuracy_score(y_test, log_model.predict(X_test)) * 100,
    2
)

rf_acc = round(
    accuracy_score(y_test, rf_model.predict(X_test)) * 100,
    2
)

# =========================================================
# BEST MODEL
# =========================================================

if rf_acc > log_acc:

    best_model = rf_model

    best_model_name = "Random Forest"

else:

    best_model = log_model

    best_model_name = "Logistic Regression"

# =========================================================
# LABELS
# =========================================================

labels = {

    0: "POOR",

    1: "AVERAGE",

    2: "EXCELLENT"
}

# =========================================================
# HOME ROUTE
# =========================================================

@app.route("/", methods=["GET", "POST"])

def home():

    prediction = None

    probability = None

    status = ""

    error = None

    if request.method == "POST":

        study = float(request.form["study"])

        attendance = float(request.form["attendance"])

        exam = float(request.form["exam"])

        # VALIDATION

        if study < 0 or attendance < 0 or exam < 0:

            error = "Negative values are not allowed."

        elif attendance > 100:

            error = "Attendance cannot exceed 100%."

        elif exam > 100:

            error = "Exam score cannot exceed 100."

        else:

            input_data = np.array([[
                study,
                attendance,
                exam
            ]])

            input_data = scaler.transform(input_data)

            result = best_model.predict(input_data)[0]

            probs = best_model.predict_proba(input_data)[0]

            probability = round(
                np.max(probs) * 100,
                2
            )

            prediction = labels[result]

            # COLORS

            if prediction == "EXCELLENT":

                status = "excellent"

            elif prediction == "AVERAGE":

                status = "average"

            else:

                status = "poor"

    return render_template(

        "index.html",

        prediction=prediction,

        probability=probability,

        status=status,

        error=error,

        best_model=best_model_name,

        log_acc=log_acc,

        rf_acc=rf_acc
    )

# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":

    app.run(debug=True)