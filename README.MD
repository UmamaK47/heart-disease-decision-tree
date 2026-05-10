# Heart Disease Prediction using Decision Tree

This project is a machine learning implementation of a **Decision Tree Classifier** to predict whether a patient has heart disease based on medical attributes.

---

## Dataset
The project uses the **Cleveland Heart Disease dataset**, which includes features like:
- Age
- Chest pain type
- Cholesterol level
- Blood pressure
- Maximum heart rate
- And more

Target:
- 0 → No heart disease  
- 1 → Heart disease  

---

## Workflow
1. Data loading and cleaning  
2. Exploratory Data Analysis (EDA)  
3. Feature selection using Mutual Information  
4. Model training (Decision Tree)  
5. Pruning to reduce overfitting  
6. Evaluation using accuracy & confusion matrix  
7. Prediction on new patients  

---

## Model Performance
- Full Tree (unpruned): Overfits data  
- Pruned Tree: Better generalization and improved test accuracy  

---

## Tech Stack
- Python  
- Pandas  
- NumPy  
- Scikit-learn  
- Matplotlib  
- Seaborn  

---

## How to Run

```bash
pip install -r requirements.txt
python decision_tree_heart_disease_prediction.py