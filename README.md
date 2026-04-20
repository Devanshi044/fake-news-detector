# VeritasAI — Fake News Detection System
Final Year Project | Flask + scikit-learn + TF-IDF

## 📁 Project Structure
```
fake-news-detector/
├── dataset/
│   ├── Fake.csv        ← download from Kaggle
│   └── True.csv        ← download from Kaggle
├── model/              ← auto-created after training
│   ├── model.pkl
│   ├── vectorizer.pkl
│   └── accuracy.txt
├── templates/
│   ├── index.html
│   └── result.html
├── app.py
├── train_model.py
└── requirements.txt
```

## 🚀 Setup Steps

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Dataset
- Go to: https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset
- Download `Fake.csv` and `True.csv`
- Place both files inside the `dataset/` folder

### 3. Train the Model
```bash
python train_model.py
```
Expected output:
```
📊 Accuracy: ~99.5%
✅ Model saved to model/model.pkl
```

### 4. Run the Web App
```bash
python app.py
```
Open: http://127.0.0.1:5000

## 🛠 Tech Stack
| Layer      | Tool                          |
|------------|-------------------------------|
| ML Model   | PassiveAggressiveClassifier   |
| Vectorizer | TF-IDF (10K features, bigrams)|
| Backend    | Flask                         |
| Frontend   | HTML + CSS                    |
| Dataset    | Kaggle (50K articles)         |

## 📊 API Endpoint
```
POST /api/predict
Content-Type: application/json

{ "text": "Your news article here..." }

Response:
{ "prediction": "FAKE", "confidence": 87.3, "is_fake": true }
```
