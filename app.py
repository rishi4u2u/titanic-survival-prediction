from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load model
pipe = pickle.load(open('rf_pipe.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html', survived=None)

@app.route('/predict', methods=['POST'])
def predict():
    Pclass = int(request.form['Pclass'])
    Sex = request.form['Sex']
    Age = float(request.form['Age'])
    SibSp = int(request.form['SibSp'])
    Parch = int(request.form['Parch'])
    Fare = float(request.form['Fare'])
    Embarked = request.form['Embarked']

    cols = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
    df = pd.DataFrame([[Pclass, Sex, Age, SibSp, Parch, Fare, Embarked]], columns=cols)

    pred = pipe.predict(df)[0]  # 1 or 0

    return render_template('index.html', survived=int(pred))

if __name__ == '__main__':
    app.run(debug=True)
