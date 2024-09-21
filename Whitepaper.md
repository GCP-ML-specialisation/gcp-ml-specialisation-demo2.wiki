# Demo 2
## Business Goals

The primary business goal is to predict the customer's purchase amount during the Black Friday sales event. By accurately predicting purchase amounts, the business can better understand customer behaviour, optimise inventory management, tailor marketing strategies, and improve overall sales performance. The machine learning use case here is a regression problem, where the task is to predict a continuous target variable (the purchase amount) based on a set of input features (customer demographics, product details, etc.). Specifically, an XGBoost regression model (XGBRegressor) is used to make these predictions.

The machine learning solution, through the XGBoost regression model, is expected to provide accurate predictions of
purchase amounts. This can help address the business goal in several ways:
1. Customer Insights: By analysing the predictions, the business can gain insights into customer purchasing behaviour and preferences. This can inform targeted marketing campaigns and personalised offers.
2. Inventory Optimisation: Accurate predictions allow for better demand forecasting, ensuring that inventory levels are optimised to meet expected sales, thereby reducing overstock and stockouts.
3. Revenue Forecasting: Predicting purchase amounts helps in forecasting revenue more accurately, aiding in financial planning and resource allocation.
4. Enhanced Customer Experience: Understanding purchasing patterns can lead to improved customer experiences through personalised recommendations and better service delivery during high-traffic periods like Black Friday.
By integrating this machine learning solution into the business workflow, the company can leverage data-driven decision-
making to enhance operational efficiency and customer satisfaction.
## Data Exploration

**Initial Data Cleaning:**
* The basic_preprocessing component drops unnecessary columns like User_ID, Product_ID, and Product_Category_3, which were deemed non-essential for the prediction task and could introduce some bias
* Missing values in Product_Category_2were imputed using the mode of the column because it was deemed that the null values were missing at random and don’t have a significant impact on the overall distribution of the data

**Transformation and Encoding:**
* The feature_engineering component performs label encoding on categorical features such as Age, City_Category, and Stay_In_Current_City_Years, converting them into numeric formats to make the features usable by the XGBoost algorithm
* Gender mapping was manually handled to convert the Gender column into binary values.

```python
## Dropping User_id and Product_ID
    df_train = df_train.drop("User_ID", axis=1)
    df_train = df_train.drop("Product_ID", axis=1)
    df_train = df_train.drop("Product_Category_3", axis=1)

    ## Imputing missing values with mode
    df_train["Product_Category_2"].mode()[0]
    df_train["Product_Category_2"] = df_train["Product_Category_2"].fillna(
        df_train["Product_Category_2"].mode()[0]
    )

    df_train.to_csv(dataset_train.path + ".csv", index=False)
``````
## Feature Engineering

Feature engineering was not extensively performed because
XGBoost inherently manages many aspects of data
transformation.

However, some feature engineering steps were still
executed to prevent potential performance degradation:
* Categorical variables encoding
* Normalisation / scaling features
* Handling missing data

## Preprocessing and the data pipeline

We utilised Vertex AI Pipelines to automate the entire machine learning workflow, including data preprocessing, training, and deployment. Within the Vertex AI environment, we leveraged Kubeflow Pipelines to orchestrate and manage the flow of the pipeline. The pipeline, as defined and compiled in the JSON snippet above, includes components, their inputs and outputs, and the code for each step. This JSON file specifies the entire workflow, detailing the sequence of operations and data flow between components. Then we use that generated json to run a pipeline job using VertexAI Pipelines.

```python
@dsl.pipeline(
    name="BF Pipeline",
    description="Pipeline to predict purchased amount using the Black Friday Dataset",
    pipeline_root=PIPELINE_ROOT,
)
def pipeline(
    train_name: str = "train.csv",
    BUCKET_URI: str = BUCKET_URI,
    raw_folder: str = "raw_data/",
):

    pre_processed_df = basic_preprocessing(
        bucket_URI=BUCKET_URI,
        folder=raw_folder,
        train=train_name,
    )
    feature_engineered_df = data_transformation(
        df_train=pre_processed_df.outputs["dataset_train"],
    )
    ready_dataset = train_validation_test_split(
        df_train=feature_engineered_df.outputs["dataset_train"]
    )

    model = training_hyperp_tuning(
        df_train=ready_dataset.outputs["dataset_train"],
    )

    model_evaluation(
        test_set=ready_dataset.outputs["dataset_valid"],
        training_model=model.outputs["trained_model"],
    )

    deploy_rf_model(
        model=model.outputs["trained_model"],
        project_id=PROJECT_ID,
    )


compiler.Compiler().compile(
    pipeline_func=pipeline,
    package_path=config["pipeline"]["template_path"],
)
```

```python

job = aip.PipelineJob(
    display_name=DISPLAY_NAME,
    enable_caching=False,
    template_path=config["pipeline"]["template_path"],
    pipeline_root=f"{BUCKET_URI}pipeline_root/",
)

job.run()
```
## Machine Learning model design and selection

The RandomForest Regressor was chosen for this project due to several key advantages it offers, especially in the context of predicting purchase amounts from the Black Friday dataset:

Robustness to Overfitting: RandomForest is known for its robustness to overfitting, especially when dealing with complex datasets with many variables. This characteristic makes it exceptionally reliable for making accurate predictions without the need for extensive parameter tuning.

* Feature Importance: RandomForest also provides insights into feature importance. This capability allows us to identify which features are most influential in predicting outcomes, aiding in effective feature engineering and enhancing model interpretability.
* Handling of Non-linear Data: RandomForest can handle non-linear relationships between features more effectively than many other algorithms. This is particularly beneficial for datasets like the Black Friday dataset, where the interactions between different features can be complex and non-linear.
* Parallel Processing: RandomForest leverages parallel processing, allowing it to efficiently manage large datasets by constructing multiple trees simultaneously. This significantly speeds up the training process and makes it scalable for larger datasets.

## Machine learning model training and development

The algorithm does not suffer from overfitting, and its
performance on the test set is quite acceptable.

We observed a slight improvement after hyperparameter optimisation, resulting in an average RMSE of 0.37. This value is generated with respect to the log1p transformation. To better understand how much error in dollars means, we need to revert the predictions back to the original scale by applying the inverse transformation. The inverse of log1p is expm1, which calculates ex−1e^x - 1ex−1. RMSEoriginal ≈exp(0.37)−1 = 0.45 => the predictions are off by about 450$ on average.

```python

regressor **=** RandomForestRegressor(n_estimators**=**10, random_state**=**0)

param_dist **=** {
    "max_depth": randint(5, 15),  *# Maximum depth of the tree*
    "n_estimators": randint(9, 13),
    "min_samples_leaf": randint(1, 3),
}

param_comb **=** 5

random_search **=** RandomizedSearchCV(
    regressor,
    param_distributions**=**param_dist,
    n_iter**=**param_comb,
    scoring**=**"neg_root_mean_squared_error",
    cv**=**10,
    verbose**=**0,
)

random_search**.**fit(X_train, y_train)
regressor_best **=** random_search**.**best_estimator_

regr_y_pred **=** regressor_best**.**predict(X_test)
print('Test set MAE',mean_absolute_error(y_test, regr_y_pred))
print('Test set MSE',mean_squared_error(y_test, regr_y_pred))
print('Test R2_Score',r2_score(y_test, regr_y_pred))
print("Test RMSE of Regressor Model is ",sqrt(mean_squared_error(y_test, regr_y_pred)))

```
## Machine learning model evaluation

The RandomForestRegressor performs quite well on the test set after
hyperparameter tuning. We calculated 4 different metrics MAE, MSE, R2_Score and RMSE.

The algorithm does not suffer from overfitting, and its performance is quite
acceptable. We observed a slight improvement after hyperparameter
optimization, resulting in an average RMSE of 0.3

## Fairness Analysis

Key Risk: Models trained on demographic data can reinforce biases, leading to unfair treatment of certain customer groups. A good example are cases where certain demographics (e.g., lower income, specific genders) may receive fewer or less favourable promotions.
* **Bias Detection:**
  * Compare predictions with and without demographic features to identify reliance on sensitive attributes.
  * Use Fairness Indicators to measure performance across different groups.
* **Bias Mitigation:**
  * Remove demographic features (e.g., age,gender) to reduce bias but may lower accuracy.
  * Apply MinDiff to adjust predictions and minimise disparities across groups.
* **Ethical Consideration:** Even with mitigation, biases may persist—consider using the model for inventory or revenue forecasting instead of marketing


