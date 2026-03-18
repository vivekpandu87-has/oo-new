
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc, confusion_matrix
import io

st.set_page_config(page_title="Universal Bank Loan Dashboard", layout="wide")

st.title("🏦 Universal Bank: Personal Loan Campaign Dashboard")
st.markdown("This dashboard leverages AI to optimize marketing spend by predicting loan acceptance probabilities.")

# Load Data
@st.cache_data
def load_data():
    df = pd.read_csv('UniversalBank.csv')
    df['Experience'] = df['Experience'].apply(lambda x: max(x, 0))
    return df

df = load_data()

tabs = st.tabs(["📊 Descriptive Analytics", "🤖 Model Evaluation", "🎯 Prescriptive & Predictions"])

with tabs[0]:
    st.header("Descriptive Analytics: Understanding our Customers")
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Income Distribution vs Loan Acceptance")
        fig, ax = plt.subplots()
        sns.histplot(data=df, x='Income', hue='Personal Loan', kde=True, ax=ax, palette='viridis')
        st.pyplot(fig)
        st.write("Customers with higher annual income (typically >$100k) show a significantly higher propensity to accept personal loans.")

    with col2:
        st.subheader("Credit Card Spending (CCAvg)")
        fig, ax = plt.subplots()
        sns.boxplot(x='Personal Loan', y='CCAvg', data=df, ax=ax, palette='magma')
        st.pyplot(fig)
        st.write("Average monthly credit card spend is a strong indicator; high spenders are more likely to require personal loans for liquidity.")

    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10,6))
    sns.heatmap(df.drop(['ID', 'ZIP Code'], axis=1).corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=ax)
    st.pyplot(fig)
    st.write("Income, CCAvg, and CD Account status show the strongest positive correlation with Personal Loan acceptance.")

with tabs[1]:
    st.header("Model Performance Evaluation")
    
    # Preprocessing
    X = df.drop(['ID', 'ZIP Code', 'Personal Loan'], axis=1)
    y = df['Personal Loan']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    
    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42)
    }
    
    metrics_list = []
    roc_data = {}
    conf_matrices = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        y_score = model.predict_proba(X_test)[:, 1]
        
        metrics_list.append({
            "Model": name,
            "Train Acc": f"{accuracy_score(y_train, y_train_pred):.2%}",
            "Test Acc": f"{accuracy_score(y_test, y_test_pred):.2%}",
            "Precision": f"{precision_score(y_test, y_test_pred):.2%}",
            "Recall": f"{recall_score(y_test, y_test_pred):.2%}",
            "F1-Score": f"{f1_score(y_test, y_test_pred):.2%}"
        })
        
        fpr, tpr, _ = roc_curve(y_test, y_score)
        roc_data[name] = (fpr, tpr, auc(fpr, tpr))
        conf_matrices[name] = confusion_matrix(y_test, y_test_pred)

    st.table(pd.DataFrame(metrics_list))
    st.write("The table above compares the models. Random Forest and Gradient Boosting generally offer higher recall, which is crucial for capturing as many potential leads as possible.")

    col_roc, col_cm = st.columns([1, 1])
    
    with col_roc:
        st.subheader("Combined ROC Curve")
        fig, ax = plt.subplots()
        for name, (fpr, tpr, area) in roc_data.items():
            ax.plot(fpr, tpr, label=f'{name} (AUC = {area:.2f})')
        ax.plot([0, 1], [0, 1], 'k--')
        ax.set_xlabel('FPR')
        ax.set_ylabel('TPR')
        ax.legend()
        st.pyplot(fig)

    with col_cm:
        st.subheader("Confusion Matrices")
        selected_model = st.selectbox("Select Model for CM", list(models.keys()))
        cm = conf_matrices[selected_model]
        cm_perc = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        fig, ax = plt.subplots()
        labels = [f'{v}\n({p:.1%})' for v, p in zip(cm.flatten(), cm_perc.flatten())]
        labels = np.asarray(labels).reshape(2,2)
        sns.heatmap(cm, annot=labels, fmt='', cmap='Blues', ax=ax)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        st.pyplot(fig)

with tabs[2]:
    st.header("Prescriptive Analytics & Batch Prediction")
    st.markdown("### 🎯 Strategic Insights")
    st.write("1. **Target High Income Earners:** Concentrate budget on customers with Income > $110k.")
    st.write("2. **Leverage CD Account Status:** Existing CD account holders have a significantly higher conversion rate.")
    st.write("3. **Education Matters:** Professional/Advanced degree holders (Levels 2 & 3) are better targets than undergrads.")
    
    st.divider()
    st.subheader("Upload New Lead Data")
    uploaded_file = st.file_uploader("Upload a CSV file for prediction (ensure columns match UniversalBank.csv format without 'Personal Loan')", type="csv")
    
    if uploaded_file:
        test_df = pd.read_csv(uploaded_file)
        # Handle Experience if present
        if 'Experience' in test_df.columns:
            test_df['Experience'] = test_df['Experience'].apply(lambda x: max(x, 0))
        
        # Prepare for prediction (drop ID and Zip if they exist)
        features = test_df.drop(['ID', 'ZIP Code'], axis=1, errors='ignore')
        
        # Use Random Forest as default predictor
        rf_model = models["Random Forest"]
        preds = rf_model.predict(features)
        probs = rf_model.predict_proba(features)[:, 1]
        
        test_df['Loan_Prediction'] = preds
        test_df['Acceptance_Probability'] = probs
        
        st.write("Prediction Results (Top 10):")
        st.dataframe(test_df.head(10))
        
        # Download button
        csv = test_df.to_csv(index=False).encode('utf-8')
        st.download_button("Download Predictions CSV", data=csv, file_name="predicted_leads.csv", mime='text/csv')

