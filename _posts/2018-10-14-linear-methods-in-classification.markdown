---
title: Linear methods in classification
layout: post
date: 2018-10-14 18:00
image: "/assets/images/dslogo.png"
headerImage: true
tag:
- datascience
- python
- classification
- sklearn
- statsmodels
- regression
star: true
category: blog
author: alexolar
description: Using data from a science article I tried to predict and classify cancer types based on different protein levels.
---


### Linear methods in classification

1, Load data
- (A), Download data from http://science.sciencemag.org/content/early/2018/01/17/science.aar3247
- (B), Load protein levels, and convert them to numerical values if necessary
- (C), Inspect missing values, and drop patients with missing values in protein levels
- (D), Load cancer labels

2, Logisic regression with Statsmodels
- (A), Fit a logistic regression using statsmodels to cancer/normal binary labels using protein levels as inputs
- (B), Evaluate the logloss and the accuracy of the fit.
- (C), Evaluate the ROC, and AUC of the fit.

3, Hepatocellular carcinoma 
- (A), Fit a logistic regression using statsmodels to Hepatocellular carcinoma (liver cancer)/normal binary labels.
- (B), Select the 4 most significant proteins and repeat the fit.
- (C), Select the 1 most significant protein and repeat the fit.
- (D), Compare the ROC, and AUC of the fits with 4 and 1 proteins. Which would you use when screening for cancers?
- (E), Interpret the results using the wikipedia page of Hepatocellular carcinoma. 

4, Cross validation
- (A), Fit logistic regression using statsmodels to cancer/normal binary labels using protein levels as inputs using 5 fold cross-validation
- (B), Calculate the mean and the std of AUC values for the 5 folds, and plot the 5 ROC curves on the same plot.

5, Sklearn
- (A), Fit a logistic regression using scikit-learn to cancer/normal binary labels using protein levels as inputs
- (B), Compare the coefficient with the statsmodels /assets/images/20181014/output, are they the same? If not why not?
- (C), Fit logistic regression using sklearn to cancer/normal binary labels using protein levels as inputs using 5 fold cross-validation, Calculate the mean and the std of AUC values for the 5 folds, and plot the 5 ROC curves on the same plot.
- (D),  Fit linear discriminant analysis using sklearn to cancer/normal binary labels using protein levels as inputs using 5 fold cross-validation, Calculate the mean and the std of AUC values for the 5 folds, and plot the 5 ROC curves on the same plot. Is it better than logistic regression?
- (E), Fit a logistic regression using scikit-learn to the multi class problem with a different class for each cancer type and one for normals. Evaluate predictions with the confusion matrix, interpret the result matrix.

## 1. Loading data


```python
%pylab inline
import pandas as pd
```

    Populating the interactive namespace from numpy and matplotlib



```python
xls = pd.ExcelFile('aar3247_Cohen_SM_Tables-S1-S11.xlsx') # modified excel file
proteins = pd.read_excel(xls, 'Table S3')
protein_levels = pd.read_excel(xls, 'Table S6')
cancerTypes = pd.read_excel(xls, 'Table S11')
protein_levels.columns.values
```




    array(['Patient ID #', 'Sample ID #', 'Tumor type', 'AJCC Stage',
           'AFP (pg/ml)', 'Angiopoietin-2 (pg/ml)', 'AXL (pg/ml)',
           'CA-125 (U/ml)', 'CA 15-3 (U/ml)', 'CA19-9 (U/ml)', 'CD44 (ng/ml)',
           'CEA (pg/ml)', 'CYFRA 21-1 (pg/ml)', 'DKK1 (ng/ml)',
           'Endoglin (pg/ml)', 'FGF2 (pg/ml)', 'Follistatin (pg/ml)',
           'Galectin-3 (ng/ml)', 'G-CSF (pg/ml)', 'GDF15 (ng/ml)',
           'HE4 (pg/ml)', 'HGF (pg/ml)', 'IL-6 (pg/ml)', 'IL-8 (pg/ml)',
           'Kallikrein-6 (pg/ml)', 'Leptin (pg/ml)', 'Mesothelin (ng/ml)',
           'Midkine (pg/ml)', 'Myeloperoxidase (ng/ml)', 'NSE (ng/ml)',
           'OPG (ng/ml)', 'OPN (pg/ml)', 'PAR (pg/ml)', 'Prolactin (pg/ml)',
           'sEGFR (pg/ml)', 'sFas (pg/ml)', 'SHBG (nM)',
           'sHER2/sEGFR2/sErbB2 (pg/ml)', 'sPECAM-1 (pg/ml)', 'TGFa (pg/ml)',
           'Thrombospondin-2 (pg/ml)', 'TIMP-1 (pg/ml)', 'TIMP-2 (pg/ml)',
           'CancerSEEK Logistic Regression Score', 'CancerSEEK Test Result'],
          dtype=object)




```python
tumorsAndProteinLevels = np.array(['Tumor type','AFP (pg/ml)', 'Angiopoietin-2 (pg/ml)', 'AXL (pg/ml)',
        'CA-125 (U/ml)', 'CA 15-3 (U/ml)', 'CA19-9 (U/ml)', 'CD44 (ng/ml)','CEA (pg/ml)', 'CYFRA 21-1 (pg/ml)', 
        'DKK1 (ng/ml)', 'Endoglin (pg/ml)', 'FGF2 (pg/ml)', 'Follistatin (pg/ml)', 'Galectin-3 (ng/ml)',
        'G-CSF (pg/ml)', 'GDF15 (ng/ml)', 'HE4 (pg/ml)', 'HGF (pg/ml)', 'IL-6 (pg/ml)', 'IL-8 (pg/ml)',
        'Kallikrein-6 (pg/ml)', 'Leptin (pg/ml)', 'Mesothelin (ng/ml)', 'Midkine (pg/ml)', 'Myeloperoxidase (ng/ml)',
        'NSE (ng/ml)', 'OPG (ng/ml)', 'OPN (pg/ml)', 'PAR (pg/ml)', 'Prolactin (pg/ml)', 'sEGFR (pg/ml)',
        'sFas (pg/ml)', 'SHBG (nM)', 'sHER2/sEGFR2/sErbB2 (pg/ml)', 'sPECAM-1 (pg/ml)', 'TGFa (pg/ml)',
        'Thrombospondin-2 (pg/ml)', 'TIMP-1 (pg/ml)', 'TIMP-2 (pg/ml)'])
```


```python
# Remove * and ** values
plvls = protein_levels[tumorsAndProteinLevels].applymap(lambda x: float(x[2:]) if type(x)==str and x[0:2]=="**" else x)
plvls = plvls.applymap(lambda x: float(x[1:]) if type(x)==str and x[0:1]=="*" else x)

# Drop rows containing NaN or missing value
plvls = plvls.dropna(axis='rows')

# Extract cancer types for all the corresponding protein levels
cancer_types = np.array(list(map(lambda x: 1 if x=="Normal" else 0, plvls['Tumor type'].values)))
plvls = plvls[tumorsAndProteinLevels[1:]].values
```


```python
# normalizing the data (subtracting the mean, division by standard deviation and rescaling)
from sklearn.preprocessing import normalize
plvls = normalize(plvls, axis=1)
```

## 2. Logistic regression with the Statsmodels package


```python
import statsmodels.formula.api as sm
import statsmodels.tools as smt
from sklearn.model_selection import train_test_split
```


```python
# Splitting the randomized data 20%-80%
X_train, X_test, y_train, y_test = train_test_split(
    smt.add_constant(plvls), cancer_types, test_size=0.20, random_state=42)
```


```python
# Logistic model on binary cancer -> healthy or not
logistic_model = sm.Logit(y_train, X_train)
# basinhopping seems to be the best option
results = logistic_model.fit(method='basinhopping', full_/assets/images/20181014/output=True, disp=False)
```


```python
# result summmary with quite a lot of significant values
print(results.summary())
```

                               Logit Regression Results                           
    ==============================================================================
    Dep. Variable:                      y   No. Observations:                 1442
    Model:                          Logit   Df Residuals:                     1402
    Method:                           MLE   Df Model:                           39
    Date:                Sun, 14 Oct 2018   Pseudo R-squ.:                  0.5260
    Time:                        16:16:13   Log-Likelihood:                -469.52
    converged:                       True   LL-Null:                       -990.62
                                            LLR p-value:                3.343e-193
    ==============================================================================
                     coef    std err          z      P>|z|      [0.025      0.975]
    ------------------------------------------------------------------------------
    const          0.6179      1.130      0.547      0.584      -1.596       2.832
    x1            -3.5648      2.072     -1.720      0.085      -7.626       0.497
    x2            -5.1758      7.442     -0.696      0.487     -19.761       9.409
    x3             8.4626      8.132      1.041      0.298      -7.476      24.401
    x4         -1072.2033    869.301     -1.233      0.217   -2776.002     631.596
    x5           133.7899    535.807      0.250      0.803    -916.373    1183.953
    x6         -2660.6347    717.613     -3.708      0.000   -4067.130   -1254.140
    x7           715.0622   1090.299      0.656      0.512   -1421.885    2852.009
    x8           -16.5196      5.908     -2.796      0.005     -28.098      -4.941
    x9           -17.6961      7.773     -2.277      0.023     -32.931      -2.461
    x10           60.0308   2.69e+04      0.002      0.998   -5.27e+04    5.29e+04
    x11           33.6418     11.386      2.955      0.003      11.325      55.959
    x12          678.4214    153.279      4.426      0.000     377.999     978.843
    x13          -25.4510     13.958     -1.823      0.068     -52.808       1.906
    x14          164.9013   2126.032      0.078      0.938   -4002.044    4331.847
    x15          -14.5937     36.676     -0.398      0.691     -86.477      57.290
    x16          -28.3794    2.1e+04     -0.001      0.999   -4.11e+04     4.1e+04
    x17           -4.0994      3.047     -1.345      0.179     -10.072       1.874
    x18          -92.3439    108.150     -0.854      0.393    -304.313     119.626
    x19        -2647.4581    492.010     -5.381      0.000   -3611.780   -1683.136
    x20          118.5085    268.786      0.441      0.659    -408.302     645.319
    x21           13.7558      3.925      3.504      0.000       6.062      21.450
    x22           -0.0878      0.648     -0.135      0.892      -1.359       1.183
    x23         -146.6598    675.122     -0.217      0.828   -1469.874    1176.554
    x24          -17.4008     11.097     -1.568      0.117     -39.150       4.349
    x25        -1012.8077    331.946     -3.051      0.002   -1663.410    -362.205
    x26         1863.6624    586.686      3.177      0.001     713.779    3013.546
    x27          -76.7920   1.09e+04     -0.007      0.994   -2.15e+04    2.13e+04
    x28           -3.6174      0.751     -4.818      0.000      -5.089      -2.146
    x29            1.2690      2.398      0.529      0.597      -3.431       5.969
    x30           -4.7910      0.712     -6.731      0.000      -6.186      -3.396
    x31           46.2570      8.806      5.253      0.000      28.998      63.516
    x32            5.9591      3.099      1.923      0.054      -0.115      12.033
    x33         -240.5185    129.526     -1.857      0.063    -494.385      13.348
    x34           -7.3954      5.868     -1.260      0.208     -18.896       4.105
    x35           15.0890      5.857      2.576      0.010       3.610      26.568
    x36          533.9580    361.203      1.478      0.139    -173.987    1241.903
    x37            0.1667      1.495      0.112      0.911      -2.763       3.097
    x38           -2.8206      0.910     -3.100      0.002      -4.604      -1.037
    x39            4.1492      1.066      3.891      0.000       2.059       6.239
    ==============================================================================



```python
# logloss is the negative loglike function
logloss = -logistic_model.loglike(results.params)
print("Logloss :", logloss)
```

    Logloss : 469.52120980811753



```python
train_prediction = results.predict(X_test)
pred = np.array(list(map(lambda x: 1 if x > 0.5 else 0, train_prediction)))
truth = y_test
```


```python
from sklearn import metrics as ms
```


```python
print("Accuracy : %.1f%%" % (100.*ms.accuracy_score(truth, pred)))
```

    Accuracy : 84.2%



```python
fpr, tpr, threshold = ms.roc_curve(truth, pred)
```


```python
plt.figure(figsize=(5.,5.))
lw = 2
plt.plot(fpr, tpr, color='darkorange',lw=lw, label="AUC = %.3f " % ms.auc(fpr, tpr))
plt.plot([0, 1], [0, 1], color='navy', lw=lw, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.0])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc="lower right")
plt.show()
```


![png](/assets/images/20181014/output_17_0.png)


## 3. Hepatocellular carcinoma


```python
# Remove * and ** values
plvls = protein_levels[tumorsAndProteinLevels].applymap(lambda x: float(x[2:]) if type(x)==str and x[0:2]=="**" else x)
plvls = plvls.applymap(lambda x: float(x[1:]) if type(x)==str and x[0:1]=="*" else x)

# Drop rows containing NaN or missing value
plvls = plvls.dropna(axis='rows')

# Extract lung cancer and healthy statistics for all the corresponding protein levels
# lung_cancers = plvls.loc[plvls['Tumor type'] == 'Lung']
# no_cancers = plvls.loc[plvls['Tumor type'] == 'Normal']

# concat dataframes
df = plvls
cancers = np.array(list(map(lambda x: 1 if x=="Lung" else 0, df['Tumor type'].values)))
plevels = normalize(df.values[:,1:])
```


```python
# Splitting the randomized data 20%-80%
X_train, X_test, y_train, y_test = train_test_split(
    plevels, cancers, test_size=0.20, random_state=42)
```


```python
# Logistic model on binary cancer -> healthy or not
logistic_model = sm.Logit(y_train, X_train)
# basinhopping seems to be the best option
results = logistic_model.fit(method='basinhopping', full_/assets/images/20181014/output=True, disp=False)
```


```python
# result summmary with quite a lot of significant values
print(results.summary())
```

                               Logit Regression Results                           
    ==============================================================================
    Dep. Variable:                      y   No. Observations:                 1442
    Model:                          Logit   Df Residuals:                     1403
    Method:                           MLE   Df Model:                           38
    Date:                Sun, 14 Oct 2018   Pseudo R-squ.:                  0.2468
    Time:                        16:16:19   Log-Likelihood:                -241.27
    converged:                       True   LL-Null:                       -320.31
                                            LLR p-value:                 1.370e-16
    ==============================================================================
                     coef    std err          z      P>|z|      [0.025      0.975]
    ------------------------------------------------------------------------------
    x1            -2.3657      1.587     -1.491      0.136      -5.476       0.745
    x2             4.6784     11.504      0.407      0.684     -17.869      27.226
    x3           -60.3163     16.888     -3.572      0.000     -93.416     -27.217
    x4          -769.8548    461.398     -1.669      0.095   -1674.178     134.468
    x5           798.5442    384.206      2.078      0.038      45.513    1551.575
    x6          -336.0815    384.750     -0.874      0.382   -1090.177     418.014
    x7           -66.9826   1996.587     -0.034      0.973   -3980.221    3846.256
    x8             0.8635      1.128      0.765      0.444      -1.348       3.075
    x9             1.0404      2.071      0.502      0.615      -3.018       5.099
    x10           -1.6494   5.64e+04  -2.93e-05      1.000    -1.1e+05     1.1e+05
    x11           24.2989      9.943      2.444      0.015       4.811      43.787
    x12         -151.7372    290.912     -0.522      0.602    -721.914     418.439
    x13            6.3070     20.967      0.301      0.764     -34.788      47.402
    x14          -47.9024   4435.309     -0.011      0.991   -8740.947    8645.143
    x15         -101.0329     77.335     -1.306      0.191    -252.607      50.541
    x16            7.6311   2.73e+04      0.000      1.000   -5.36e+04    5.36e+04
    x17          -11.3219      6.791     -1.667      0.096     -24.633       1.989
    x18         -562.5972    217.919     -2.582      0.010    -989.710    -135.484
    x19          998.9219    321.319      3.109      0.002     369.149    1628.695
    x20         -173.2017    727.395     -0.238      0.812   -1598.869    1252.466
    x21            7.7661      6.210      1.251      0.211      -4.405      19.937
    x22           -2.0126      0.608     -3.312      0.001      -3.204      -0.822
    x23          183.5842   1142.975      0.161      0.872   -2056.605    2423.774
    x24           20.4156     14.011      1.457      0.145      -7.045      47.876
    x25         -546.5319    691.389     -0.790      0.429   -1901.629     808.565
    x26         -703.6240   1120.388     -0.628      0.530   -2899.544    1492.296
    x27           56.8181   1.86e+04      0.003      0.998   -3.64e+04    3.65e+04
    x28            0.2294      0.566      0.406      0.685      -0.879       1.338
    x29            7.9731      3.956      2.016      0.044       0.220      15.726
    x30            0.9552      0.320      2.982      0.003       0.327       1.583
    x31          -31.2224     17.397     -1.795      0.073     -65.320       2.875
    x32          -19.2718     17.768     -1.085      0.278     -54.096      15.553
    x33         -598.3440    370.122     -1.617      0.106   -1323.770     127.082
    x34           -4.1786     10.895     -0.384      0.701     -25.532      17.175
    x35           -3.2441     11.004     -0.295      0.768     -24.812      18.324
    x36          150.0190    326.332      0.460      0.646    -489.581     789.619
    x37            3.1368      1.815      1.729      0.084      -0.420       6.693
    x38           -2.3905      0.790     -3.027      0.002      -3.939      -0.842
    x39            3.7818      1.435      2.636      0.008       0.969       6.594
    ==============================================================================



```python
# logloss is the negative loglike function
logloss = -logistic_model.loglike(results.params)
print("Logloss :", logloss)

train_prediction = results.predict(X_test)
pred = np.array(list(map(lambda x: 1 if x > 0.5 else 0, train_prediction)))
truth = y_test

print("Accuracy : %.1f%%" % (100.*ms.accuracy_score(truth, pred)))
```

    Logloss : 241.26818198498043
    Accuracy : 94.5%



```python
fpr, tpr, threshold = ms.roc_curve(truth, pred)

plt.figure(figsize=(5.,5.))
lw = 2
plt.plot(fpr, tpr, color='darkorange',lw=lw, label="AUC = %.3f " % ms.auc(fpr, tpr))
plt.plot([0, 1], [0, 1], color='navy', lw=lw, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.0])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc="lower right")
plt.show()
```


![png](/assets/images/20181014/output_24_0.png)



```python
# Most significant protein levels
ind = results.pvalues.argsort()[:4]
print(ind)
sign_plevels = plevels[:, ind]
sign_plevels
```

    [ 2 21 18 37]





    array([[2.99281194e-02, 6.26711618e-01, 9.35274393e-05, 4.66386776e-01],
           [1.15268487e-02, 8.80223852e-01, 8.84583042e-05, 3.07361389e-01],
           [3.94300247e-02, 2.56732398e-02, 1.08278346e-04, 2.18138191e-01],
           ...,
           [3.64489389e-03, 3.73884208e-02, 3.66426213e-05, 3.63183830e-01],
           [6.00903180e-03, 2.68872885e-02, 8.45019448e-05, 4.59624242e-01],
           [7.17632174e-03, 4.49049015e-01, 5.28617705e-05, 4.25124162e-01]])



### The most significant value seems to be at index 2 which is the third row from plvls thus it is the AFP protein's level. It is confirmed by the wikipedia page as well that it is an indicator of lung cancer. However, even though the accuracy of the predicted values is good, the model is not and that can be seen on the ROC curve.


```python
# Redoing the fit and everything

# Splitting the randomized data 20%-80%
X_train, X_test, y_train, y_test = train_test_split(
    sign_plevels, cancers, test_size=0.20, random_state=42)

# Logistic model on binary cancer -> healthy or not
logistic_model = sm.Logit(y_train, X_train)
# basinhopping seems to be the best option
results = logistic_model.fit(method='basinhopping', full_/assets/images/20181014/output=True, disp=False)

# result summmary with quite a lot of significant values
print(results.summary())

# logloss is the negative loglike function
logloss = -logistic_model.loglike(results.params)
print("Logloss :", logloss)

train_prediction = results.predict(X_test)
pred = np.array(list(map(lambda x: 1 if x > 0.5 else 0, train_prediction)))
truth = y_test

print("Accuracy : %.1f%%" % (100.*ms.accuracy_score(truth, pred)))

fpr, tpr, threshold = ms.roc_curve(truth, pred)

plt.figure(figsize=(5.,5.))
lw = 2
plt.plot(fpr, tpr, color='darkorange',lw=lw, label="AUC = %.3f " % ms.auc(fpr, tpr))
plt.plot([0, 1], [0, 1], color='navy', lw=lw, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.0])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc="lower right")
plt.show()
```

                               Logit Regression Results                           
    ==============================================================================
    Dep. Variable:                      y   No. Observations:                 1442
    Model:                          Logit   Df Residuals:                     1438
    Method:                           MLE   Df Model:                            3
    Date:                Sun, 14 Oct 2018   Pseudo R-squ.:                 0.05435
    Time:                        16:16:20   Log-Likelihood:                -302.90
    converged:                       True   LL-Null:                       -320.31
                                            LLR p-value:                 1.329e-07
    ==============================================================================
                     coef    std err          z      P>|z|      [0.025      0.975]
    ------------------------------------------------------------------------------
    x1           -51.4781     11.096     -4.639      0.000     -73.226     -29.730
    x2            -2.0428      0.517     -3.953      0.000      -3.056      -1.030
    x3             7.3291    218.565      0.034      0.973    -421.050     435.708
    x4            -2.7037      0.393     -6.885      0.000      -3.473      -1.934
    ==============================================================================
    Logloss : 302.90334908985494
    Accuracy : 94.5%



![png](/assets/images/20181014/output_27_1.png)


## 4. Cross validation


```python
# Remove * and ** values
plvls = protein_levels[tumorsAndProteinLevels].applymap(lambda x: float(x[2:]) if type(x)==str and x[0:2]=="**" else x)
plvls = plvls.applymap(lambda x: float(x[1:]) if type(x)==str and x[0:1]=="*" else x)

# Drop rows containing NaN or missing value
plvls = plvls.dropna(axis='rows')

# Extract cancer types for all the corresponding protein levels
cancer_types = np.array(list(map(lambda x: 1 if x=="Normal" else 0, plvls['Tumor type'].values)))
plvls = plvls[tumorsAndProteinLevels[1:]].values

# Normalizing the values as well
plvls = normalize(plvls, axis=1)

# Cross validate
def cross_validate(plvls, cancer_types, k_fold=5):
    logloss = []
    accuracy = []
    fpr = dict()
    tpr = dict()
    auc = []
    for i in range(k_fold):
        # Splitting the randomized data 20%-80%
        X_train, X_test, y_train, y_test = train_test_split(plvls, cancer_types,
                                                            test_size=1./k_fold,
                                                            random_state=42*i + (137-i)*k_fold)

        # Logistic model on binary cancer -> healthy or not
        logistic_model = sm.Logit(y_train, X_train)
        # basinhopping seems to be the best option
        results = logistic_model.fit(method='basinhopping', full_/assets/images/20181014/output=True, disp=False)

        # logloss is the negative loglike function
        logloss.append(-logistic_model.loglike(results.params))

        train_prediction = results.predict(X_test)
        pred = np.array(list(map(lambda x: 1 if x > 0.5 else 0, train_prediction)))
        truth = y_test

        accuracy.append(100.*ms.accuracy_score(truth, pred))

        fpr[i], tpr[i], threshold = ms.roc_curve(truth, pred)
        
        auc.append(ms.auc(fpr[i], tpr[i]))
        
    return logloss, accuracy, auc, fpr, tpr

def plot_cross_validated_data(values, k_fold=5):
    
    logloss, accuracy, auc, fpr, tpr = values
    
    print("Mean Accuracy = %.1f%%" % np.mean(accuracy))
    if(len(logloss) > 0):
        print("\t\t Mean logloss = %.3f" % np.mean(logloss))
    
    plt.figure(figsize=(8.,8.))
    lw = 2
    cmap = ['r', 'g', 'b', 'c', 'darkorange']
    for i in range(k_fold):
        plt.plot(fpr[i], tpr[i], color=cmap[i%5],lw=lw, linestyle='--', label="AUC = %.3f " % auc[i])
    plt.plot([0, 1], [0, 1], color='navy', lw=lw, linestyle='-', label="Mean AUC = %.3f +/- %.3f" %
             (np.mean(auc), np.std(auc)))
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.0])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc="lower right")
    plt.show()
```


```python
values = cross_validate(plvls, cancer_types)
```


```python
plot_cross_validated_data(values)
```

    Mean Accuracy = 85.1%
    		 Mean logloss = 470.454



![png](/assets/images/20181014/output_31_1.png)


## 5. Scikit comparison


```python
from sklearn.linear_model import LogisticRegression
```


```python
# Splitting the randomized data 20%-80%
X_train, X_test, y_train, y_test = train_test_split(plvls, cancer_types,
                                            test_size=0.2, random_state=42)

clf = LogisticRegression(random_state=137, solver='lbfgs').fit(X_train, y_train)
```


```python
clf.coef_
```




    array([[-9.48707744e-01,  1.83903929e-02,  7.95491459e-01,
            -2.52954480e-02,  3.05955892e-04, -7.56440297e-02,
             9.15254779e-03, -2.67799468e+00, -8.16559492e-01,
             6.23163704e-04,  9.88404739e-01,  4.74152986e-02,
             1.17032345e-01,  7.70760276e-04, -9.34918494e-03,
            -3.84480629e-04, -7.18391518e-01, -9.01026951e-02,
            -3.18421447e-02, -7.51784431e-03,  2.11467676e+00,
             1.16728461e+00,  1.90117408e-03, -3.44293734e-01,
            -2.54546830e-02,  1.85846906e-02, -2.52367752e-04,
            -2.46246869e+00,  1.74366466e+00, -2.97473230e+00,
             2.01660531e+00,  1.33148112e+00,  9.52140907e-04,
             1.83475532e+00,  2.70761855e+00,  1.27181348e-02,
             2.10712966e-01, -7.35910282e-01,  5.88527779e+00]])




```python
smclf = sm.Logit(y_train, X_train).fit(method='basinhopping', full_/assets/images/20181014/output=True, disp=False)
```


```python
smclf.params
```




    array([-3.25101415e+00, -5.33467453e+00,  8.94371208e+00, -1.07864400e+03,
            1.40772509e+02, -2.64030731e+03,  7.19033658e+02, -1.61976205e+01,
           -1.82599514e+01,  5.35665876e+01,  3.33287235e+01,  6.76085873e+02,
           -2.58640904e+01,  1.64759355e+02, -1.36839950e+01, -2.38445356e+01,
           -3.87617551e+00, -9.37390332e+01, -2.64323116e+03,  1.16111725e+02,
            1.38793236e+01,  2.31448624e-01, -1.39099075e+02, -1.80529704e+01,
           -1.00807677e+03,  1.86437291e+03, -6.88778010e+01, -3.28492987e+00,
            1.23962108e+00, -4.52190356e+00,  4.72540520e+01,  6.06214095e+00,
           -2.49471887e+02, -8.16212111e+00,  1.54698006e+01,  5.22191737e+02,
            3.34828249e-01, -2.42129416e+00,  4.38482418e+00])



### They differ so maybe the problem doesn't have one solution or doesn't have one best solution. Also the methods with which they are looking for a solution differ as well.


```python
# Cross validate
def scikit_cross_validate(model, plvls, cancer_types, k_fold=5):
    logloss = []
    accuracy = []
    fpr = dict()
    tpr = dict()
    auc = []
    for i in range(k_fold):
        # Splitting the randomized data 20%-80%
        X_train, X_test, y_train, y_test = train_test_split(plvls, cancer_types,
                                                            test_size=1./k_fold,
                                                            random_state=137*i + i*42, shuffle=True)

        # Logistic model on binary cancer -> healthy or not
        clf = model.fit(X_train, y_train)

        train_prediction = clf.predict(X_test)
        pred = np.array(list(map(lambda x: 1 if x > 0.5 else 0, train_prediction)))
        truth = y_test

        accuracy.append(100.*ms.accuracy_score(truth, pred))

        fpr[i], tpr[i], threshold = ms.roc_curve(truth, pred)
        
        auc.append(ms.auc(fpr[i], tpr[i]))
        
    return logloss, accuracy, auc, fpr, tpr
```


```python
values = scikit_cross_validate(LogisticRegression(random_state=42, solver='newton-cg'), 
                               plvls, cancer_types)
```


```python
plot_cross_validated_data(values)
```

    Mean Accuracy = 79.3%



![png](/assets/images/20181014/output_41_1.png)


### The results with scikit are 'worse' however the minimization method is different so Statsmodels and Scikit must get different solutions.


```python
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
```


```python
values = scikit_cross_validate(LinearDiscriminantAnalysis(), plvls, cancer_types)
```


```python
plot_cross_validated_data(values)
```

    Mean Accuracy = 84.0%



![png](/assets/images/20181014/output_45_1.png)


### Linear discriminant analysis seems to fit the data best so far.


```python
# Remove * and ** values
plvls = protein_levels[tumorsAndProteinLevels].applymap(lambda x: float(x[2:]) if type(x)==str and x[0:2]=="**" else x)
plvls = plvls.applymap(lambda x: float(x[1:]) if type(x)==str and x[0:1]=="*" else x)

# Drop rows containing NaN or missing value
plvls = plvls.dropna(axis='rows')

# Extract cancer types for all the corresponding protein levels
cancer_types = plvls['Tumor type'].values
plvls = plvls[tumorsAndProteinLevels[1:]].values

# Splitting the randomized data 20%-80%
X_train, X_test, y_train, y_test = train_test_split(plvls, cancer_types,
                                            test_size=0.2, random_state=42)

clf = LogisticRegression(random_state=137, solver='lbfgs', multi_class='multinomial').fit(X_train, y_train)
```


```python
pred = clf.predict(X_test)
```


```python
conf_matrix = ms.confusion_matrix(y_test, pred, labels=clf.classes_)
conf_matrix
```




    array([[ 12,  11,   0,   0,   0,  22,   1,   3,   0],
           [  3,  43,   0,   0,   4,  16,   1,   0,   2],
           [  0,  10,   1,   0,   0,   3,   0,   1,   0],
           [  0,   1,   0,   4,   0,   0,   0,   1,   1],
           [  1,  10,   0,   0,   4,   4,   0,   1,   0],
           [  3,   5,   0,   0,   1, 148,   0,   0,   1],
           [  0,   4,   0,   0,   1,   1,   3,   0,   1],
           [  0,   3,   0,   0,   0,  15,   1,   2,   0],
           [  2,   7,   0,   0,   0,   1,   0,   0,   2]])




```python
import itertools

conf_matrix = normalize(conf_matrix)
plt.figure(figsize=(10.,10.))
plt.imshow(conf_matrix, interpolation='nearest', cmap=plt.cm.Blues)
plt.title("Normalized confusion table of\n multinomial logistic regression model\n")
plt.colorbar()
tick_marks = np.arange(clf.classes_.size)
plt.xticks(tick_marks, clf.classes_, rotation=60)
plt.yticks(tick_marks, clf.classes_)
fmt = '.2f'
thresh = conf_matrix.max() / 2.
for i, j in itertools.product(range(conf_matrix.shape[0]), range(conf_matrix.shape[1])):
    plt.text(j, i, format(conf_matrix[i, j], fmt), horizontalalignment="center",
            color="white" if conf_matrix[i, j] > thresh else "black")
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.tight_layout()
```


![png](/assets/images/20181014/output_50_0.png)


### What we can learn from this? It is clear that our prediction is not that good. We predicted most of the healthy people helathy but we predicted most of the patients with Pancreas cancer healthy. Not only could we not figure out too well the cancers but also the model categorized most of cancers as Colorectum, however, I must mention that most of cancers is indeed colorectum so our model is not a complete failure.

### It is also intersting that the model was capeable of identifying breast and ovary cancer pretty well and even liver cancer was identified quiet well. 

## @Regards, Alex