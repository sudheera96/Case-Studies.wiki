# Table of Contents
**1. Problem Statement & Hypothesis Generation**

**2. Data Exploration**

**3. Data Cleaning**
*   Missing Value Imputation

**4. Data Manipulation a.k.a Feature Engineering**

**5. Machine Learning**

a.   Imbalanced Techniques

* Oversampling
* Undersampling
* SMOTE

b. naive Bayes

# 1. Problem Statement and Hypothesis Generation
## The Problem Statement
> Given various features, the aim is to build a predictive model to determine the income level for people in US. The income levels are binned at below 50K and above 50K.

From the problem statement, it’s evident that this is a **binary classification problem**.

Generating hypothesis is the most crucial step in building models. Yet, most analysts tend to overlook this step. In simple words, this technique enlightens our way by indicating which direction (set of variables) to choose.

This step should be practiced before looking at the data. This is done to think broadly and not be constrained by what is available. In this step, we’ll create a laundry list of factors which we think could influence the prediction metrics. 

Let’s think of some hypothesis which can influence the outcome. Here is a set of hypothesis to get you started:

Hò : There is no significant impact of the variables (below) on the dependent variable.

Ha : There exists a significant impact of the variables (below) on the dependent variable.

* Age
* Marital Status
* Income
* Family Members
* No. of Dependents
* Tax Paid
* Investment (Mutual Fund, Stock)
* Return from Investments
* Education
* Spouse Education
* Nationality
* Occupation
* Region in US
* Race
* Occupation category

# 2. Data Exploration
