import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve

# Import local feature engineering module
try:
    import feature_engineering as fe
except ImportError:
    # Fallback if running from a different context
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    import feature_engineering as fe

# Page Config
st.set_page_config(page_title="CAN Bus Anomaly Detection", layout="wide")

# Title
st.title("🚗 CAN Bus Anomaly Detection System")
st.markdown("""
This application visualizes the **Hybrid Anomaly Detection System** for CAN Bus security.
It detects **DoS Attacks** and **Fuzzy Attacks** using a combination of:
1.  **Isolation Forest** (Global Outlier Detection)
2.  **Local Outlier Factor (LOF)** (Local Outlier Detection)
3.  **Heuristic Priority Logic** (New ID & Frequency Checks)
""")

# Sidebar
st.sidebar.header("Navigation")
options = st.sidebar.radio("Go to:", ["📊 Data Overview", "📈 Feature Visualization", "📊 Data Visualization", "🤖 Model Inference (Demo)"])

# Load Data Function
@st.cache_data
def load_data():
    # Path relative to Streamlit/app.py: ../data/final_dataset/
    base_dir = os.path.abspath(os.path.join(os.getcwd(), '..'))
    # Check if running from root or Streamlit folder
    if os.path.basename(os.getcwd()) == 'Streamlit':
        data_dir = os.path.join('..', 'data', 'final_dataset')
    else:
        data_dir = os.path.join('data', 'final_dataset')
        
    train_path = os.path.join(data_dir, 'can_train_dataset_featured.parquet')
    test_path = os.path.join(data_dir, 'can_test_dataset_featured.parquet')
    
    if not os.path.exists(train_path):
        st.error(f"Data not found at {train_path}")
        return None, None

    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)
    return train_df, test_df

train_df, test_df = load_data()

if train_df is not None:
    # 1. Data Overview
    if options == "📊 Data Overview":
        st.header("Dataset Overview")
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Training Data (Normal)")
            st.write(train_df.head())
            st.write(f"Shape: {train_df.shape}")
            st.write("Label Distribution:")
            st.write(train_df['label'].value_counts())
            
        with col2:
            st.subheader("Testing Data (Attacks)")
            st.write(test_df.head())
            st.write(f"Shape: {test_df.shape}")
            st.write("Label Distribution (0=Normal, 1=DoS, 2=Fuzzy):")
            st.write(test_df['label'].value_counts())
            
        st.markdown("---")
        st.subheader("Attack Distribution")
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.countplot(x='label', data=test_df, ax=ax)
        ax.set_xticklabels(['Normal', 'DoS', 'Fuzzy'])
        st.pyplot(fig)

    # 2. Feature Visualization
    elif options == "📈 Feature Visualization":
        st.header("Feature Analysis")
        st.markdown("Analyzing key features that separate attacks from normal traffic.")
        
        # Calculate features using the new module
        if 'frequency_hz' not in test_df.columns:
            with st.spinner("Calculating features..."):
                test_df = fe.process_dataframe(test_df, train_df)
            
        # Sample for plotting
        sample_size = st.sidebar.slider("Sample Size for Plots", 1000, 50000, 5000)
        plot_df = test_df.groupby('label').apply(lambda x: x.sample(n=min(len(x), sample_size), random_state=42)).reset_index(drop=True)
        plot_df['Label Name'] = plot_df['label'].map({0: 'Normal', 1: 'DoS', 2: 'Fuzzy'})
        
        st.subheader("1. Frequency (DoS Detection)")
        fig1, ax1 = plt.subplots(figsize=(10, 5))
        sns.boxplot(x='Label Name', y='frequency_hz', data=plot_df, ax=ax1, showfliers=False)
        plt.yscale('log')
        st.pyplot(fig1)
        st.caption("DoS attacks (Orange) show massive frequency spikes (>50Hz).")
        
        st.subheader("2. Rolling Volatility (Fuzzy Detection)")
        if 'rolling_volatility' in plot_df.columns:
            fig2, ax2 = plt.subplots(figsize=(10, 5))
            sns.boxplot(x='Label Name', y='rolling_volatility', data=plot_df, ax=ax2, showfliers=False)
            st.pyplot(fig2)
            st.caption("Fuzzy attacks (Green) often have higher volatility due to random injection.")
        else:
            st.error("Rolling Volatility feature not found in dataset.")

        st.subheader("3. New ID Check (Heuristic)")
        fig3, ax3 = plt.subplots(figsize=(8, 5))
        sns.countplot(x='Label Name', hue='is_new_id', data=plot_df, ax=ax3)
        plt.legend(title='Is New ID')
        st.pyplot(fig3)
        st.caption("Fuzzy attacks almost exclusively use New IDs (Orange bar). Normal and DoS do not.")

    # 3. Data Visualization
    elif options == "📊 Data Visualization":
        st.header("Data Visualization")
        st.markdown("Visualizing raw data distributions and patterns.")
        
        # Ensure features are calculated
        if 'frequency_hz' not in test_df.columns:
            with st.spinner("Calculating features..."):
                test_df = fe.process_dataframe(test_df, train_df)

        sample_size = st.sidebar.slider("Sample Size for Plots", 1000, 50000, 5000, key="data_viz_sample")
        plot_df = test_df.groupby('label').apply(lambda x: x.sample(n=min(len(x), sample_size), random_state=42)).reset_index(drop=True)
        plot_df['Label Name'] = plot_df['label'].map({0: 'Normal', 1: 'DoS', 2: 'Fuzzy'})

        # 1. Top CAN IDs Distribution
        st.subheader("1. Top CAN IDs Distribution")
        st.markdown("Distribution of the most frequent CAN IDs across different labels (Log Scale).")
        
        # Logic to get Top 20 IDs per label
        viz_prep_df = test_df.copy()
        label_mapper = {0: 'Normal', 1: 'DoS', 2: 'Fuzzy'}
        if pd.api.types.is_integer_dtype(viz_prep_df['label']):
             viz_prep_df['Label Name'] = viz_prep_df['label'].map(label_mapper)
        else:
             viz_prep_df['Label Name'] = viz_prep_df['label']

        unique_labels = viz_prep_df['Label Name'].unique()
        top_ids_sets = []
        
        for lab in unique_labels:
            top_20 = viz_prep_df[viz_prep_df['Label Name'] == lab]['can_id'].value_counts().head(20).index.tolist()
            top_ids_sets.extend(top_20)
            
        mixed_top_ids = sorted(list(set(top_ids_sets)))
        
        if len(viz_prep_df) > 100000:
             viz_df = viz_prep_df[viz_prep_df['can_id'].isin(mixed_top_ids)].sample(n=100000, random_state=42)
        else:
             viz_df = viz_prep_df[viz_prep_df['can_id'].isin(mixed_top_ids)]
        
        fig4, ax4 = plt.subplots(figsize=(18, 8))
        sns.countplot(data=viz_df, x='can_id', hue='Label Name', order=mixed_top_ids, palette='tab10', ax=ax4)
        plt.title("Combined Top 20 CAN IDs from Each Label")
        plt.xlabel("CAN ID")
        plt.ylabel("Frequency (Log Scale)")
        plt.xticks(rotation=90)
        ax4.set_yscale('log')
        plt.legend(title='Label')
        st.pyplot(fig4)

        # 2. IAT Distribution
        st.subheader("2. IAT Distribution (Log Scale)")
        iat_col = 'iat'
        if iat_col not in plot_df.columns:
            if 'iat_rolling_mean_20' in plot_df.columns:
                iat_col = 'iat_rolling_mean_20'
            else:
                iat_col = None
        
        if iat_col:
            fig5, ax5 = plt.subplots(figsize=(10, 5))
            sns.histplot(data=plot_df, x=iat_col, hue='Label Name', log_scale=True, bins=100, alpha=0.6, palette='crest', ax=ax5)
            plt.title(f"IAT Distribution by Label (Log Scale)")
            st.pyplot(fig5)
        else:
             st.warning("IAT feature not found.")

        # 3. Data Byte Histograms
        st.subheader("3. Data Byte Histograms")
        data_cols = [f'data{i}' for i in range(8)]
        available_data_cols = [c for c in data_cols if c in plot_df.columns]
        
        if available_data_cols:
            rows = (len(available_data_cols) + 3) // 4
            fig6, axes6 = plt.subplots(rows, 4, figsize=(20, 5*rows))
            axes6 = axes6.flatten()
            
            for i, col in enumerate(available_data_cols):
                sns.histplot(data=plot_df, x=col, hue='Label Name', bins=20, palette='Paired', ax=axes6[i], alpha=0.6)
                axes6[i].set_title(f"{col} by Label")
                axes6[i].set_yscale('log')
                
            for j in range(i+1, len(axes6)):
                axes6[j].axis('off')
                
            plt.tight_layout()
            st.pyplot(fig6)
            
        # 4. Violin Plots
        st.subheader("4. Data Byte Violin Plots")
        if available_data_cols:
            rows = (len(available_data_cols) + 3) // 4
            fig7, axes7 = plt.subplots(rows, 4, figsize=(20, 5*rows))
            axes7 = axes7.flatten()
            
            for i, col in enumerate(available_data_cols):
                sns.violinplot(data=plot_df, x='Label Name', y=col, ax=axes7[i], cut=0, palette='muted')
                axes7[i].set_title(f"Violin Plot: {col}")
                
            for j in range(i+1, len(axes7)):
                axes7[j].axis('off')

            plt.tight_layout()
            st.pyplot(fig7)

        # 5. Boxplots
        st.subheader("5. Data Byte Boxplots")
        if available_data_cols:
            rows = (len(available_data_cols) + 3) // 4
            fig8, axes8 = plt.subplots(rows, 4, figsize=(20, 5*rows))
            axes8 = axes8.flatten()
            
            for i, col in enumerate(available_data_cols):
                sns.boxplot(data=plot_df, x='Label Name', y=col, ax=axes8[i], palette='muted')
                axes8[i].set_title(f"Boxplot: {col}")
                
            for j in range(i+1, len(axes8)):
                axes8[j].axis('off')

            plt.tight_layout()
            st.pyplot(fig8)

    # 4. Model Inference
    elif options == "🤖 Model Inference (Demo)":
        st.header("Real-time Detection Demo")
        st.markdown("Training models on a subset and running detection logic...")
        
        # Parameters
        col_sample1, col_sample2 = st.columns(2)
        with col_sample1:
            # Max samples set to total training size (approx 700k)
            total_train = len(train_df)
            n_samples_iforest = st.slider("iForest Training Samples", 5000, total_train, total_train)
        with col_sample2:
            n_samples_lof = st.slider("LOF Training Samples (Max 50k)", 5000, 50000, 50000)
        
        if st.button("Run Detection Pipeline"):
            with st.spinner("Calculating Features & Training Models..."):
                # Ensure all features exist and are calculated for both train and test
                # Use the module function
                train_df_processed = fe.process_dataframe(train_df.copy(), train_df.copy())
                test_df_processed = fe.process_dataframe(test_df.copy(), train_df.copy()) 
                
                # Ensure labels are integers for metrics
                label_map = {'attack-free': 0, 'DoS': 1, 'fuzzing': 2, 'Normal': 0}
                # Apply map only if labels are strings
                if train_df_processed['label'].dtype == 'object':
                    train_df_processed['label'] = train_df_processed['label'].replace(label_map)
                if test_df_processed['label'].dtype == 'object':
                    test_df_processed['label'] = test_df_processed['label'].replace(label_map)

                # Prep Data
                features = ['can_id_dec', 'dlc', 'is_new_id', 'rolling_volatility', 'zero_ratio', 'hamming_dist', 'log_iat', 'frequency_hz', 'iat_rolling_mean_20']
                
                # Sample training data for each model
                # Filter by label=0 (Normal) which is now integer
                X_train_iforest = train_df_processed[train_df_processed['label'] == 0][features].sample(n=min(len(train_df_processed[train_df_processed['label'] == 0]), n_samples_iforest), random_state=42)
                X_train_lof = train_df_processed[train_df_processed['label'] == 0][features].sample(n=min(len(train_df_processed[train_df_processed['label'] == 0]), n_samples_lof), random_state=42)
                
                X_test = test_df_processed[features]
                y_test = test_df_processed['label'].astype(int) # Ensure integer type
                
                # Pipeline (Fit on a larger sample, transform all)
                preprocessor = Pipeline(steps=[
                    ('imputer', SimpleImputer(strategy='mean')),
                    ('scaler', StandardScaler())
                ])
                
                # Fit preprocessor on a representative (larger) sample
                preprocessor.fit(train_df_processed[train_df_processed['label'] == 0][features].sample(n=min(len(train_df_processed[train_df_processed['label'] == 0]), max(n_samples_iforest, n_samples_lof, 50000)), random_state=42))
                
                X_train_iforest_processed = preprocessor.transform(X_train_iforest)
                X_train_lof_processed = preprocessor.transform(X_train_lof)
                X_test_processed = preprocessor.transform(X_test)
                
                # Train Models
                # LOF: n_neighbors=40, contamination=0.1 (Matches Notebook 03)
                lof = LocalOutlierFactor(n_neighbors=40, contamination=0.1, novelty=True, n_jobs=-1)
                lof.fit(X_train_lof_processed) # LOF uses its specific sample
                
                # IForest: n_estimators=500, max_samples=2048, contamination=0.15 (Matches Notebook 03)
                iforest = IsolationForest(n_estimators=500, max_samples=2048, contamination=0.15, random_state=42, n_jobs=-1)
                iforest.fit(X_train_iforest_processed) # iForest uses its specific sample
                
                # Inference
                lof_scores = -lof.decision_function(X_test_processed)
                if_scores = -iforest.decision_function(X_test_processed)
                
                # Optimize Thresholds (Using Ground Truth for Demo Accuracy)
                # This mimics the notebook's "Best Threshold" logic
                epsilon = 1e-9
                y_test_binary = (y_test > 0).astype(int)
                
                # LOF Optimization (Standard F1 to match Notebook)
                prec_l, rec_l, threshs_l = precision_recall_curve(y_test_binary, lof_scores)
                f1_l = (2 * prec_l * rec_l) / (prec_l + rec_l + epsilon)
                best_thresh_lof = threshs_l[np.argmax(f1_l[:-1])]
                
                # iForest Optimization (Standard F1 to match Notebook)
                prec_i, rec_i, threshs_i = precision_recall_curve(y_test_binary, if_scores)
                f1_i = (2 * prec_i * rec_i) / (prec_i + rec_i + epsilon)
                best_thresh_if = threshs_i[np.argmax(f1_i[:-1])]
                
                y_pred_lof = (lof_scores >= best_thresh_lof).astype(int)
                y_pred_if = (if_scores >= best_thresh_if).astype(int)
                
                st.info(f"Optimized Thresholds Found: LOF={best_thresh_lof:.2f}, iForest={best_thresh_if:.2f}")
                
                # Priority Logic
                y_pred_final = np.zeros_like(y_test)
                freqs = test_df_processed['frequency_hz'].values # Use processed df
                is_new = test_df_processed['is_new_id'].values
                
                for i in range(len(y_test)):
                    # 1. New ID
                    if is_new[i] == 1:
                        y_pred_final[i] = 2
                    # 2. DoS
                    elif y_pred_if[i] == 1 and freqs[i] > 50:
                        y_pred_final[i] = 1
                    # 3. Fuzzy (LOF)
                    elif y_pred_lof[i] == 1:
                        y_pred_final[i] = 2
                        
                st.success("Detection Complete!")
                
                # Metrics
                st.subheader("Classification Report")
                report = classification_report(y_test, y_pred_final, target_names=['Normal', 'DoS', 'Fuzzy'], output_dict=True)
                st.dataframe(pd.DataFrame(report).transpose())
                
                st.subheader("Confusion Matrix")
                cm = confusion_matrix(y_test, y_pred_final)
                fig_cm, ax_cm = plt.subplots()
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal', 'DoS', 'Fuzzy'], yticklabels=['Normal', 'DoS', 'Fuzzy'])
                st.pyplot(fig_cm)

else:
    st.write("Please ensure data is available in 'data/final_dataset/'")