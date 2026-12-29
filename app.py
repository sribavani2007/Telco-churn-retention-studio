import streamlit as st
import pandas as pd
import joblib
import shap
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Telco Churn ML Dataflow Studio", page_icon="🔀", layout="wide")

if "stage" not in st.session_state:
    st.session_state.stage = 6
if "selected_op" not in st.session_state:
    st.session_state.selected_op = "⚡ Apply Model"

st.markdown("""
<style>
.stApp { background-color: #f1f5f9; color: #0f172a; }
.top-bar { background-color: #2b303a; color: #ffffff; padding: 12px 20px; border-radius: 6px; display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; }
.inspector-card { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 16px; margin-top: 10px; margin-bottom: 12px; }
.sb-op { font-size: 0.8rem; padding: 3px 8px; margin: 2px 0; border-radius: 4px; color: #475569; background: #f8fafc; border-left: 3px solid #cbd5e1; }
.sb-op-active { border-left: 3px solid #2563eb; background: #eff6ff; color: #1e3a8a; font-weight: 600; }
.op-detail { background: #f8fafc; border: 1px solid #cbd5e1; border-left: 4px solid #2563eb; border-radius: 6px; padding: 12px 16px; margin: 10px 0 14px 0; }
div[data-testid="stHorizontalBlock"] button {
    border-radius: 8px !important;
    font-weight: 700 !important;
    font-size: 0.8rem !important;
    white-space: pre-wrap !important;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_assets():
    pipe = joblib.load("churn_pipeline.joblib")
    cols = joblib.load("feature_cols.joblib")
    df = pd.read_csv("telco_data.csv")
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)
    return pipe, cols, df

pipe, cols, raw_df = load_assets()

op_notes = {
    "🗄️ Add Data": ("Active", "Ingests telco_data.csv (7,043 subscribers, 21 attributes) and audits target balance (26.5% Churn vs. 73.5% Retained)."),
    "🔗 Join": ("Available", "Skipped — all subscriber demographics, billing, and service subscriptions already reside in a single unified table."),
    "📑 Union Rows": ("Available", "Skipped — no multi-region or monthly batch CSV splits required appending."),
    "🔽 Filter": ("Available", "Skipped — all 7,043 records are retained so new 0-tenure customers are not dropped."),
    "💾 Save Dataset": ("Active", "Persists the cleaned dataset and serialized pipeline artifacts (.joblib) for reproducible inference."),
    "🔄 Transform Column": ("Active", "Coerces TotalCharges from text to float (fillna(0)) and applies One-Hot Encoding (drop_first=True) across categorical fields."),
    "☑️ Select Columns": ("Active", "Drops non-predictive customerID identifier, narrowing raw attributes into 30 clean numeric features."),
    "✏️ Rename Columns": ("Available", "Skipped — original schema column names are preserved for direct traceability."),
    "🧩 Merge Columns": ("Available", "Skipped — interaction effects are captured via ratio and aggregation features in the next stage."),
    "✂️ Split Columns": ("Available", "Skipped — no composite string fields required delimiter splitting."),
    "➕ Add Columns": ("Active", "Engineers ChargeRatio = TotalCharges / (tenure + 1) and TotalServices (sum of active add-ons) to capture billing spikes and stickiness."),
    "📊 Bin (Tenure)": ("Active", "Discretizes continuous tenure into Tenure_1_2yr and Tenure_2plus milestone flags to isolate early-month churn cliffs."),
    "∑ Aggregate": ("Available", "Skipped — row-level customer granularity is required rather than cohort rollups."),
    "🗂️ Group": ("Available", "Skipped — grouping is used only inside EDA visualizations rather than model training rows."),
    "📈 Cumulative Value": ("Available", "Skipped — TotalCharges already captures cumulative lifetime billing per subscriber."),
    "🌿 Branch (Train/Test)": ("Active", "Executes a stratified 80/20 split (5,634 train / 1,409 test) prior to scaling or resampling to guarantee zero data leakage."),
    "💻 Apply Custom Script": ("Active", "Wraps SimpleImputer, StandardScaler, and SMOTE inside an imblearn Pipeline so synthetic oversampling runs strictly on training folds."),
    "⏳ Time Series Forecast": ("Available", "Skipped — formulated as cross-sectional binary churn classification rather than longitudinal forecasting."),
    "🌲 Train Binary Classifier": ("Active", "Trains tuned XGBClassifier (n_estimators=100, max_depth=3, learning_rate=0.05) achieving 0.8346 ROC-AUC and 79.1% Recall."),
    "🔢 Train Numeric Prediction": ("Available", "Skipped — target Churn is binary (0/1) rather than a continuous regression variable."),
    "🎯 Train Multi-Classifier": ("Available", "Skipped — binary outcome requires two-class probability estimation rather than multi-class."),
    "🫧 Train Clustering": ("Available", "Skipped — labeled churn outcomes enable supervised learning with higher precision than unsupervised clustering."),
    "⚡ Apply Model": ("Active", "Scores live customer profiles via pipe.predict_proba() against a cost-optimized 0.45 threshold ($500 LTV vs. $50 retention cost = $118,600 net ROI)."),
    "🧬 Apply AI Explainability": ("Active", "Computes exact TreeSHAP marginal feature attributions so retention teams see which factors drive each customer's risk score."),
    "💬 Analyze Sentiment": ("Available", "Skipped — dataset contains structured account telemetry rather than unstructured call-center text transcripts.")
}

stages = (
    (1, "🗄️ Add Data\n(7,043 × 21)", (
        ("🗄️ Add Data", True), ("🔗 Join", False), ("📑 Union Rows", False), ("🔽 Filter", False), ("💾 Save Dataset", True)
    )),
    (2, "🔄 Transform & Encode\n(30 Columns)", (
        ("🔄 Transform Column", True), ("☑️ Select Columns", True), ("✏️ Rename Columns", False), ("🧩 Merge Columns", False), ("✂️ Split Columns", False)
    )),
    (3, "📊 Add Cols & Bin\n(34 Features)", (
        ("➕ Add Columns", True), ("📊 Bin (Tenure)", True), ("∑ Aggregate", False), ("🗂️ Group", False), ("📈 Cumulative Value", False)
    )),
    (4, "⚖️ Scale & SMOTE\n(50/50 Train)", (
        ("🌿 Branch (Train/Test)", True), ("💻 Apply Custom Script", True), ("⏳ Time Series Forecast", False)
    )),
    (5, "🌲 Binary Classifier\n(XGB 0.8346)", (
        ("🌲 Train Binary Classifier", True), ("🔢 Train Numeric Prediction", False), ("🎯 Train Multi-Classifier", False), ("🫧 Train Clustering", False)
    )),
    (6, "⚡ Apply & SHAP\n(Cutoff 0.45)", (
        ("⚡ Apply Model", True), ("🧬 Apply AI Explainability", True), ("💬 Analyze Sentiment", False)
    ))
)

st.markdown("""
<div class="top-bar">
    <div><b>🔀 Telco Churn ML Dataflow &amp; Retention Studio</b> &nbsp;|&nbsp; <span style="color:#94a3b8; font-size:0.85rem;">Click any pipeline node or operation pill to inspect</span></div>
    <div style="font-size:0.85rem; color:#38bdf8;"><b>ROC-AUC: 0.8346 &nbsp;|&nbsp; Recall: 79.1% &nbsp;|&nbsp; Net ROI: $118,600</b></div>
</div>
""", unsafe_allow_html=True)

node_cols = st.columns(6)
for idx, (sid, label, ops) in enumerate(stages):
    btn_type = "primary" if st.session_state.stage == sid else "secondary"
    if node_cols[idx].button(label, key=f"node_{sid}", use_container_width=True, type=btn_type):
        st.session_state.stage = sid
        st.session_state.selected_op = ops[0][0]
        st.rerun()

st.sidebar.markdown("### 🧰 Pipeline Architecture (25 Ops)")
for sid, label, ops in stages:
    title_clean = label.replace("\n", " ")
    with st.sidebar.expander(title_clean, expanded=False):
        if st.button(f"Open {label.splitlines()[0]}", key=f"sb_btn_{sid}", use_container_width=True):
            st.session_state.stage = sid
            st.session_state.selected_op = ops[0][0]
            st.rerun()
        for op_name, used in ops:
            cls = "sb-op sb-op-active" if used else "sb-op"
            mark = " ✓" if used else ""
            st.markdown(f'<div class="{cls}">{op_name}{mark}</div>', unsafe_allow_html=True)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🎛️ Full Customer Simulator (19 Inputs)")

with st.sidebar.expander("💳 1. Billing & Account", expanded=True):
    tenure = st.slider("Tenure (Months)", 0, 72, 10)
    monthly = st.slider("Monthly Charges ($)", 18.0, 120.0, 89.0)
    total = st.number_input("Total Charges ($)", 0.0, 9000.0, float(tenure * monthly))
    contract = st.selectbox("Contract Type", ("Month-to-month", "One year", "Two year"))
    payment = st.selectbox("Payment Method", ("Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"))
    paperless = st.selectbox("Paperless Billing", ("Yes", "No"))

with st.sidebar.expander("👤 2. Customer Demographics", expanded=False):
    gender = st.selectbox("Gender", ("Female", "Male"))
    senior = st.selectbox("Senior Citizen", ("No", "Yes"))
    partner = st.selectbox("Partner", ("No", "Yes"))
    dependents = st.selectbox("Dependents", ("No", "Yes"))

with st.sidebar.expander("🌐 3. Phone & Internet Services", expanded=False):
    phone = st.selectbox("Phone Service", ("Yes", "No"))
    mult_lines = st.selectbox("Multiple Lines", ("No", "Yes", "No phone service"))
    internet = st.selectbox("Internet Service", ("Fiber optic", "DSL", "No"))
    sec = st.selectbox("Online Security", ("No", "Yes", "No internet service"))
    backup = st.selectbox("Online Backup", ("No", "Yes", "No internet service"))
    dev_prot = st.selectbox("Device Protection", ("No", "Yes", "No internet service"))
    tech = st.selectbox("Tech Support", ("No", "Yes", "No internet service"))
    tv = st.selectbox("Streaming TV", ("No", "Yes", "No internet service"))
    movies = st.selectbox("Streaming Movies", ("No", "Yes", "No internet service"))

row = dict.fromkeys(cols, 0)
row['gender'] = 1 if gender == "Female" else 0
row['SeniorCitizen'] = 1 if senior == "Yes" else 0
row['Partner'] = 1 if partner == "Yes" else 0
row['Dependents'] = 1 if dependents == "Yes" else 0
row['tenure'] = tenure
row['PhoneService'] = 1 if phone == "Yes" else 0
row['PaperlessBilling'] = 1 if paperless == "Yes" else 0
row['MonthlyCharges'] = monthly
row['TotalCharges'] = total

if mult_lines == "No phone service":
    row['MultipleLines_No phone service'] = 1
if mult_lines == "Yes":
    row['MultipleLines_Yes'] = 1
if internet == "Fiber optic":
    row['InternetService_Fiber optic'] = 1
if internet == "No":
    row['InternetService_No'] = 1

for feat_prefix, val in (
    ("OnlineSecurity", sec),
    ("OnlineBackup", backup),
    ("DeviceProtection", dev_prot),
    ("TechSupport", tech),
    ("StreamingTV", tv),
    ("StreamingMovies", movies),
):
    if val == "No internet service":
        row[f"{feat_prefix}_No internet service"] = 1
    if val == "Yes":
        row[f"{feat_prefix}_Yes"] = 1

if contract == "One year":
    row['Contract_One year'] = 1
if contract == "Two year":
    row['Contract_Two year'] = 1
if payment == "Credit card (automatic)":
    row['PaymentMethod_Credit card (automatic)'] = 1
if payment == "Electronic check":
    row['PaymentMethod_Electronic check'] = 1
if payment == "Mailed check":
    row['PaymentMethod_Mailed check'] = 1

row['ChargeRatio'] = total / (tenure + 1)
row['TotalServices'] = sum(x == "Yes" for x in (phone, mult_lines, sec, backup, dev_prot, tech, tv, movies))
row['Tenure_1_2yr'] = int(12 < tenure <= 24)
row['Tenure_2plus'] = int(tenure > 24)

df_in = pd.DataFrame([row])[cols]
prob = pipe.predict_proba(df_in)[0, 1]

curr_id, curr_label, curr_ops = stages[st.session_state.stage - 1]
st.markdown('<div class="inspector-card">', unsafe_allow_html=True)
st.markdown(f"#### 🔍 Active Node Inspector: {curr_label.replace(chr(10), ' ')}")

op_cols = st.columns(len(curr_ops))
for i, (op_name, used) in enumerate(curr_ops):
    suffix = " ✓ (Active)" if used else " (Available)"
    is_sel = st.session_state.selected_op == op_name
    if op_cols[i].button(f"{op_name}{suffix}", key=f"pill_{curr_id}_{i}", use_container_width=True, type="primary" if is_sel else "secondary"):
        st.session_state.selected_op = op_name
        st.rerun()

sel_op = st.session_state.selected_op if st.session_state.selected_op in dict(curr_ops) else curr_ops[0][0]
status_lbl, desc_txt = op_notes.get(sel_op, ("Active", ""))
border_hex = "#2563eb" if status_lbl == "Active" else "#64748b"
st.markdown(f'<div class="op-detail" style="border-left-color:{border_hex};"><b>{sel_op} [{status_lbl}]:</b> {desc_txt}</div>', unsafe_allow_html=True)

if curr_id == 1:
    c1, c2 = st.columns([1, 2])
    c1.info("Dataset Overview:\n- Loaded telco_data.csv (7,043 rows, 21 cols)\n- Target Balance: 26.5% Churn / 73.5% Retained\n- Handled 11 blank TotalCharges entries")
    c2.plotly_chart(
        px.histogram(
            raw_df,
            x="Contract",
            color="Churn",
            barmode="group",
            title="Churn Distribution by Contract",
            color_discrete_map={"No": "#2563eb", "Yes": "#dc2626"},
            height=240,
        ),
        use_container_width=True,
    )
elif curr_id == 2:
    st.success("Schema Transformation: Dropped customerID, coerced TotalCharges to float (fillna(0)), binary-encoded Yes/No fields, and One-Hot Encoded multi-category columns into 30 numeric features.")
elif curr_id == 3:
    st.info("Feature Engineering: Added ChargeRatio & TotalServices plus Tenure_1_2yr & Tenure_2plus loyalty bins, expanding the feature matrix from 30 to 34 features.")
elif curr_id == 4:
    st.warning("Leak-Free Preprocessing: Executed stratified 80/20 split (5,634 train / 1,409 test) and wrapped SimpleImputer, StandardScaler, and SMOTE inside an imblearn Pipeline.")
elif curr_id == 5:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tuned ROC-AUC", "0.8346", "+0.0223 vs Base")
    m2.metric("Churn Recall", "79.1%", "296 / 374 Caught")
    m3.metric("Decision Cutoff", "0.45", "Cost-Optimized")
    m4.metric("Net Savings", "$118,600", "$500 LTV vs $50 Cost")
    st.code("XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8)")
else:
    s1, s2 = st.columns([1, 1.4])
    with s1:
        fig_g = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=prob * 100,
            delta={'reference': 45, 'increasing': {'color': "#dc2626"}, 'decreasing': {'color': "#16a34a"}},
            number={'suffix': "%", 'font': {'size': 36}},
            title={'text': "Churn Risk vs. 45% Cutoff", 'font': {'size': 14}},
            gauge={
                'axis': {'range': (0, 100)},
                'bar': {'color': "#dc2626" if prob >= 0.45 else "#16a34a"},
                'threshold': {'line': {'color': "#2563eb", 'width': 4}, 'thickness': 0.8, 'value': 45}
            }
        ))
        fig_g.update_layout(height=250, margin=dict(t=35, b=10, l=15, r=15))
        st.plotly_chart(fig_g, use_container_width=True)
        if prob >= 0.45:
            st.error("🚨 High Churn Risk: Trigger $50 Retention Offer (+$450 Net Value).")
        else:
            st.success("✅ Low Churn Risk: Account Stable — No Discount Needed.")
    with s2:
        x_trans = pd.DataFrame(pipe[:2].transform(df_in), columns=cols)
        explainer = shap.TreeExplainer(pipe.named_steps['clf'])
        vals = explainer.shap_values(x_trans)[0]
        shap_df = pd.DataFrame({'Feature': cols, 'SHAP': vals})
        shap_df['Abs'] = shap_df['SHAP'].abs()
        shap_df = shap_df.sort_values('Abs', ascending=True).tail(10)
        shap_df['Impact'] = shap_df['SHAP'].apply(lambda x: 'Increases Churn' if x > 0 else 'Reduces Churn')
        fig_shap = px.bar(
            shap_df,
            x='SHAP',
            y='Feature',
            color='Impact',
            orientation='h',
            title="Real-Time SHAP Attribution (Top 10)",
            color_discrete_map={'Increases Churn': '#dc2626', 'Reduces Churn': '#2563eb'},
            height=300,
        )
        fig_shap.update_layout(margin=dict(t=35, b=10, l=10, r=10))
        st.plotly_chart(fig_shap, use_container_width=True)

st.markdown('</div>', unsafe_allow_html=True)
st.markdown("#### 📋 Data Preview Grid")
t_a, t_b = st.tabs(("Transformed Model Input (34 Features)", "Raw Telco Dataset Preview"))
with t_a:
    st.dataframe(df_in, use_container_width=True)
with t_b:
    st.dataframe(raw_df.head(15), use_container_width=True)