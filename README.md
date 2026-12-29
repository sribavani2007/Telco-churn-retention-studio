

##### **Telco Customer Churn \& Retention Intelligence Studio**



An end-to-end machine learning solution and interactive Dataflow Studio built to predict telecom subscriber churn, explain individual risk drivers using SHAP, and maximize retention campaign ROI.



**Live Interactive App:** https://telco-churn-retention-studio.streamlit.app/ 





###### **Why I Built This**



In subscription businesses like telecom, losing an existing customer is far more expensive than offering a targeted retention incentive. Working with the Telco subscriber dataset (7,043 accounts, 26.5% churn rate), I wanted to go beyond a static Jupyter notebook and build a system that:



1\. Handles severe class imbalance without leaking test statistics into training.



2\. Translates model probabilities into dollar savings using a realistic cost-benefit threshold.



3\. Explains why a specific customer is flagged so retention teams know what action to take.





###### **Pipeline Architecture**



All preprocessing, resampling, and classification steps are encapsulated inside a single imblearn Pipeline (churn\_pipeline.joblib):



1\. **Data Cleaning \& Schema Encoding:** Coerced TotalCharges from string to float (fillna(0) for 0-tenure accounts), dropped customerID, binary-encoded Yes/No fields, and applied One-Hot Encoding (drop\_first=True) to multi-category columns (30 base features).



2\. **Domain Feature Engineering:** Created ChargeRatio (TotalCharges / (tenure + 1)), TotalServices (sum of active add-on subscriptions), and tenure loyalty milestones (Tenure\_1\_2yr, Tenure\_2plus), expanding the matrix to 34 features.



3\. **Stratified Split \& Leak-Free Resampling:** Split the data 80/20 (5,634 train / 1,409 test) with stratification before fitting SimpleImputer, StandardScaler, and SMOTE strictly inside training folds.





4\. **Model Selection \& Regularization:** Benchmarked Logistic Regression, Random Forest, and XGBoost; tuned XGBClassifier via 5-fold StratifiedKFold and RandomizedSearchCV (n\_estimators=100, max\_depth=3, learning\_rate=0.05, subsample=0.8, colsample\_bytree=0.8).



5\. **Cost-Sensitive Thresholding \& SHAP:** Lowered the decision cutoff from 0.50 to 0.45 to reflect retention economics and integrated TreeSHAP for real-time local feature attribution.





###### **Results \& Business ROI**



|**Model**|**ROC-AUC**|**Churn Recall (Class 1)**|**Precision (Class 1)**|**Takeaway**|
|-|-|-|-|-|
|**Logistic Regression (Baseline)**|0.8244|77.0%|50.0%|Strong linear baseline|
|**Random Forest (Untuned)**|0.8152|56.0%|56.0%|Overfit to synthetic SMOTE points|
|**XGBoost (Untuned)**|0.8123|56.0%|58.0%|Overfit before depth tuning|
|**XGBoost (Tuned, Cutoff 0.45)**|**0.8346**|**79.1%**|**50.0%**|**Selected production model**|





###### **Financial Impact Breakdown**



Evaluating on the 1,409-customer test set assuming **$500 Customer** **LTV** saved per caught churner and a **$50 retention** **offer** per flagged subscriber (TP = 296, FP = 292):



**• Gross LTV Protected:** 296 × $500 = $148,000



**• Retention Campaign Cost:** (296 + 292) × $50 = $29,400



**• Projected Net Savings:** $118,600





###### **Challenges \& How I Solved Them**



**• Untuned Tree Overfitting on SMOTE:** Default Random Forest and XGBoost models memorized synthetic minority samples, dropping churn recall to 56% while Logistic Regression hit 77%. Restricting max\_depth=3, lowering learning\_rate=0.05, and adding feature/row subsampling (0.8) fixed overfitting and pushed ROC-AUC to 0.8346.



**• NaN Crashes Inside SMOTE:** Coercing blank TotalCharges entries introduced NaN values that broke nearest-neighbor distance calculations in SMOTE. Adding SimpleImputer(strategy='constant', fill\_value=0) as the first step inside the imblearn Pipeline resolved the crash cleanly without data leakage.



**• Pipeline Transformation Slicing for SHAP:** Calling .transform() directly on an imblearn Pipeline raises an AttributeError because SMOTE only supports resampling during .fit(). Slicing pipe\[:2] isolated the fitted imputer and scaler so TreeExplainer could compute exact SHAP values at inference time.



###### **Run Locally**



git clone https://github.com/sribavani2007/Telco-churn-retention-studio.git

cd Telco-churn-retention-studio

pip install -r requirements.txt

streamlit run app.py





