# 🧠 Cyberbullying Detection System (ML + Streamlit)

## 📌 Project Overview
This project is a **Machine Learning-based Cyberbullying Detection System** that analyzes text (comments, messages, meme captions) and classifies it as:

- 🚨 Cyberbullying
- 😊 Safe Content

It also provides:
- 🔥 Toxicity Level (Low / Medium / High)
- 📊 Confidence Score
- 📝 Highlighted Toxic Words
- 📂 Batch Prediction using CSV Upload

---

## 🚀 Features

- ✅ Real-time text analysis  
- ✅ Toxicity level classification  
- ✅ Confidence score for predictions  
- ✅ Highlighting harmful words  
- ✅ History tracking  
- ✅ Batch prediction using CSV upload  
- ✅ Clean and interactive UI using Streamlit  

---

## 🛠️ Tech Stack

- **Programming Language:** Python  
- **Frontend & Backend:** Streamlit  
- **Machine Learning Model:** Support Vector Machine (SVM)  
- **Text Processing:** TF-IDF Vectorization  
- **Libraries:**  
  - pandas  
  - scikit-learn  
  - joblib  
  - streamlit  

---

## 📂 Project Structure
cyberbullying-project/
│
├── data.csv
├── train_model.py
├── app.py
├── sample.csv
├── model/
│ ├── svm_model.pkl
│ ├── tfidf.pkl
