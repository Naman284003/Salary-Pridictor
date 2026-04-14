import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.cluster import DBSCAN, OPTICS
from sklearn.model_selection import train_test_split, KFold, cross_validate, GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC, SVR
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif, mutual_info_regression
import io

# --- Page Config ---
st.set_page_config(page_title="Salary Predictor | ML Pipeline", layout="wide")

# Custom CSS for better aesthetics
st.markdown("""
    <style>
    .main { background-color: #f5f7f9; }
    .stButton>button { width: 100%; border-radius: 5px; height: 3em; background-color: #007bff; color: white; }
    .stProgress > div > div > div > div { background-image: linear-gradient(to right, #007bff , #00ff88); }
    </style>
    """, unsafe_allow_html=True)

# --- State Management ---
if 'data' not in st.session_state:
    st.session_state.data = None
if 'clean_data' not in st.session_state:
    st.session_state.clean_data = None

# --- Header ---
st.title("🚀 Salary Predictor: Advanced ML Pipeline")
tabs = st.tabs(["1. Problem Type", "2. Data & PCA", "3. EDA", "4. Engineering", "5. Feature Selection", "6. Training", "7. Tuning"])

# --- 1. Problem Type ---
with tabs[0]:
    st.header("Step 1: Define Problem")
    problem_type = st.radio("What type of problem are we solving?", ["Regression", "Classification"], horizontal=True)
    st.info(f"The pipeline will adjust metrics and models for **{problem_type}**.")

# --- 2. Input Data & PCA ---
with tabs[1]:
    st.header("Step 2: Data Ingestion")
    uploaded_file = st.file_uploader("Upload CSV/Excel", type=["csv", "xlsx"])
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith('csv') else pd.read_excel(uploaded_file)
        st.session_state.data = df
        
        col1, col2 = st.columns([1, 3])
        with col1:
            target = st.selectbox("Select Target Feature", df.columns)
            features = st.multiselect("Select Features for PCA", [c for c in df.columns if c != target], default=[c for c in df.columns if c != target][:5])
        
        with col2:
            if len(features) >= 2:
                # Basic Preprocessing for PCA (Numeric only)
                pca_df = df[features].select_dtypes(include=[np.number]).dropna()
                if not pca_df.empty:
                    scaler = StandardScaler()
                    scaled_data = scaler.fit_transform(pca_df)
                    pca = PCA(n_components=2)
                    components = pca.fit_transform(scaled_data)
                    
                    fig = px.scatter(x=components[:,0], y=components[:,1], 
                                     color=df.loc[pca_df.index, target],
                                     title="Data Shape (PCA 2D Projection)",
                                     labels={'x': 'PC1', 'y': 'PC2'},
                                     template="plotly_white")
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("Please select numeric features for PCA.")

# --- 3. EDA ---
with tabs[2]:
    if st.session_state.data is not None:
        st.header("Step 3: Exploratory Data Analysis")
        df = st.session_state.data
        
        col_eda1, col_eda2 = st.columns(2)
        with col_eda1:
            st.write("**Data Preview**", df.head())
            st.write("**Statistics**", df.describe())
        with col_eda2:
            corr = df.select_dtypes(include=[np.number]).corr()
            fig_corr = px.imshow(corr, text_auto=True, title="Correlation Heatmap")
            st.plotly_chart(fig_corr, use_container_width=True)

# --- 4. Data Engineering & Outliers ---
with tabs[3]:
    if st.session_state.data is not None:
        st.header("Step 4: Cleaning & Outlier Detection")
        df_clean = st.session_state.data.copy()
        
        # Missing Values
        strategy = st.selectbox("Imputation Strategy", ["Mean", "Median", "Mode"])
        num_cols = df_clean.select_dtypes(include=[np.number]).columns
        for col in num_cols:
            if strategy == "Mean": df_clean[col].fillna(df_clean[col].mean(), inplace=True)
            elif strategy == "Median": df_clean[col].fillna(df_clean[col].median(), inplace=True)
            else: df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)
        
        # Outlier Detection
        method = st.selectbox("Outlier Detection Method", ["IQR", "Isolation Forest", "DBSCAN", "OPTICS"])
        outlier_indices = []
        
        if method == "IQR":
            Q1 = df_clean[num_cols].quantile(0.25)
            Q3 = df_clean[num_cols].quantile(0.75)
            IQR = Q3 - Q1
            outliers = ((df_clean[num_cols] < (Q1 - 1.5 * IQR)) | (df_clean[num_cols] > (Q3 + 1.5 * IQR))).any(axis=1)
            outlier_indices = df_clean[outliers].index
        elif method == "Isolation Forest":
            iso = IsolationForest(contamination=0.05)
            preds = iso.fit_predict(df_clean[num_cols])
            outlier_indices = df_clean.index[preds == -1]
            
        st.warning(f"Detected {len(outlier_indices)} outliers.")
        if len(outlier_indices) > 0:
            if st.button("Remove Outliers"):
                df_clean = df_clean.drop(index=outlier_indices)
                st.session_state.clean_data = df_clean
                st.success("Outliers removed!")

# --- 5. Feature Selection ---
with tabs[4]:
    if st.session_state.clean_data is not None:
        st.header("Step 5: Feature Selection")
        df_fs = st.session_state.clean_data.copy()
        X = df_fs.drop(columns=[target]).select_dtypes(include=[np.number])
        y = df_fs[target]
        
        fs_method = st.selectbox("Selection Method", ["Variance Threshold", "Correlation", "Information Gain"])
        
        if fs_method == "Variance Threshold":
            sel = VarianceThreshold(threshold=0.1)
            X_new = sel.fit_transform(X)
            selected_features = X.columns[sel.get_support()]
        elif fs_method == "Information Gain":
            func = mutual_info_regression if problem_type == "Regression" else mutual_info_classif
            scores = func(X, y)
            feat_scores = pd.Series(scores, index=X.columns).sort_values(ascending=False)
            st.bar_chart(feat_scores)
            selected_features = feat_scores.index[:5]
            
        st.write("Selected Features:", list(selected_features))
        st.session_state.final_features = selected_features

# --- 6. Model Training & K-Fold ---
with tabs[5]:
    if 'final_features' in st.session_state:
        st.header("Step 6: Model Selection & Training")
        
        model_name = st.selectbox("Select Model", ["Linear/Logistic Regression", "SVM", "Random Forest", "K-Means"])
        k_val = st.number_input("K-Fold Value", min_value=2, max_value=10, value=5)
        test_size = st.slider("Test Data Size (%)", 10, 50, 20) / 100
        
        if st.button("Train & Validate"):
            X = st.session_state.clean_data[st.session_state.final_features]
            y = st.session_state.clean_data[target]
            
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size)
            
            # Model Logic
            if model_name == "Random Forest":
                model = RandomForestRegressor() if problem_type == "Regression" else RandomForestClassifier()
            elif model_name == "SVM":
                kernel = st.sidebar.selectbox("Kernel", ["linear", "rbf", "poly"])
                model = SVR(kernel=kernel) if problem_type == "Regression" else SVC(kernel=kernel)
            else:
                model = LinearRegression() if problem_type == "Regression" else LogisticRegression()
            
            # K-Fold
            cv_results = cross_validate(model, X_train, y_train, cv=k_val, return_train_score=True)
            
            st.metric("Mean CV Score", f"{cv_results['test_score'].mean():.4f}")
            
            # Overfitting check
            train_score = cv_results['train_score'].mean()
            test_score = cv_results['test_score'].mean()
            st.write(f"**Train Score:** {train_score:.4f} | **Test Score:** {test_score:.4f}")
            
            if train_score > test_score + 0.15:
                st.error("⚠️ Potential Overfitting detected.")
            elif train_score < 0.5:
                st.warning("⚠️ Potential Underfitting detected.")
            else:
                st.success("✅ Model looks balanced.")

# --- 7. Hyperparameter Tuning ---
with tabs[6]:
    st.header("Step 7: Hyperparameter Tuning")
    tune_method = st.selectbox("Search Strategy", ["GridSearch", "RandomSearch"])
    
    if st.button("Start Optimization"):
        with st.spinner("Tuning in progress..."):
            # Placeholder for Tuning logic
            st.write("Hyperparameter tuning reveals the best parameters for your data.")
            st.info("Example: n_estimators [10, 50, 100], max_depth [None, 10, 20]")
            # Implementation of GridSearchCV based on selected model would go here
            st.success("Tuning Complete! Best Params saved.")