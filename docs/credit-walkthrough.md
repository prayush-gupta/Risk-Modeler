# From synthetic credit data to model validation

[Generate data](https://prayush-gupta.github.io/synthetic-data-generator/) · [Download the CSV](https://raw.githubusercontent.com/prayush-gupta/Risk-Modeler/main/docs/examples/credit-400.csv) · [See the read-only studio](https://prayush-gupta.github.io/Risk-Modeler/)

This exercise uses 400 fictional applications. You can inspect the CSV without installing anything. Training uses the [local studio](../README.md#run-locally). The hosted demo has its own December portfolio and cannot accept uploads.

## 1. Generate or download

Choose **Retail Credit Risk**, enter **400** rows and seed **42**, and leave the template defaults in place. Alternatively, download the [saved configuration](examples/credit-400.json) using GitHub’s raw download button and select **Import config**. Select **Generate Dataset**, review the preview, then **Download CSV**.

The browser export used here contained 20 columns and 32 defaults (8%). Two consecutive browser exports matched. The Python engine uses a different random stream. Use the linked CSV to work with exactly these rows.

## 2. Map the columns

Upload the CSV under **Model Studio → Upload Data**. In Explore Data select `Default_Flag` as the target. Check the target again in Risk Rules & Setup.

| Role | Column | Interpretation |
| --- | --- | --- |
| ID | Customer_ID | One identifier per application in this file. Exclude from predictors. |
| Date | Application_Date | ISO application date. Select it as the date field even for a random split. |
| Target | Default_Flag | 1 for a synthetic default, 0 otherwise. |
| Example predictors | Monthly_Income, Monthly_Obligations | Monthly amounts in the same illustrative currency. |
| Ratios | DTI, Credit_Utilization | Fractions. A DTI of 0.30 represents 30%. |

## 3. Establish a baseline

Use a random split, 70% training, three CV folds and logistic regression (LR) alone. Set **Trials per model** to 0. Keep the 0.65 correlation threshold, 35% missingness threshold and VIF check off. Run the model and open Results.

## 4. Interpret the holdout

The local API run on this CSV used seed 384 and returned **0.848 cross-validation ROC AUC**, **0.815 holdout ROC AUC** and **59.09% holdout KS**. Rounding and dependency versions can affect displayed results. AUC measures how often a default receives a higher risk score than a non-default, with half credit for ties. KS measures the largest gap between their cumulative score distributions.

The holdout AUC is about 0.034 lower. With only 32 events in the full file, this gap alone is weak evidence of overfitting. Try a chronological split and inspect event counts before comparing performance. Keep a separate final evaluation set if you use results to choose settings.

The generator creates outcomes from illustrative assumptions. These results demonstrate the workflow and do not establish real-world lending performance.
