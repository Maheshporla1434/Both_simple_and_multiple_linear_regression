import pickle
import warnings

warnings.filterwarnings('ignore')

import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

# Load models
with open('slr_mahesh.pkl', 'rb') as f:
    slr_model = pickle.load(f)

with open('mlr_mahesh.pkl', 'rb') as f:
    mlr_model = pickle.load(f)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/slr', methods=['GET', 'POST'])
def slr():
    prediction = None
    if request.method == 'POST':
        experience = float(request.form['experience'])
        input_data = np.array([[experience]])
        prediction = slr_model.predict(input_data)[0]
    return render_template('slr.html', prediction=prediction)

@app.route('/mlr', methods=['GET', 'POST'])
def mlr():
    prediction = None
    if request.method == 'POST':
        rd = float(request.form['rd_spend'])
        admin = float(request.form['administration'])
        marketing = float(request.form['marketing'])
        state_code = int(request.form['state_code'])  # State code is already encoded

        input_data = np.array([[rd, admin, marketing, state_code]])  # State is last
        prediction = mlr_model.predict(input_data)[0]
    return render_template('mlr.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)


