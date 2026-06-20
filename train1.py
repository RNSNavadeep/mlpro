import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn import metrics
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import GridSearchCV
import math
import joblib

# Loading data
file = input("enter csv file path: ").strip().strip('"\'')
df = pd.read_csv(file)

# Showing the columns data
col = df.columns.tolist()
print("Columns in the csv file are:\n")
for c in col:
    print(c)
target = input("enter target column name: ")

# Building intuition about dataset
print("shape of the dataset:\n ", df.shape)
print("data types of all the columns:\n")
print(df.dtypes)
print("first 5 rows of the dataset:\n")
print(df.head())

# Data cleaning
print("missing values count in each column:\n")
print(df.isnull().sum())
print("missing values mean in each column:\n")
print(df.isnull().mean() * 100)

# Drop columns with >= 95% missing values
cols_to_drop = df.columns[df.isnull().mean() * 100 >= 95]
if len(cols_to_drop) > 0:
    df.drop(columns=cols_to_drop, inplace=True)
    print("columns with null values >= 95% were deleted....\nnow the remaining columns are:\n")
    col = df.columns.tolist()
    for c in col:
        print(c)

# Data imputation (separate features from target)
features = [c for c in col if c != target]
cat_col = []
num_col = []
for c in features:
    if df[c].dtype == 'object':
        cat_col.append(c)
    else:
        num_col.append(c)

# Impute features
if num_col:
    si1 = SimpleImputer(strategy="mean")
    df[num_col] = si1.fit_transform(df[num_col])
if cat_col:
    si2 = SimpleImputer(strategy="most_frequent")
    df[cat_col] = si2.fit_transform(df[cat_col])

# Impute target if necessary
if df[target].isnull().sum() > 0:
    target_imputer = SimpleImputer(strategy="most_frequent")
    df[[target]] = target_imputer.fit_transform(df[[target]])

print("null values after imputation:")
print(df.isnull().sum())

# Handling duplicates
dc = df.duplicated().sum()
print("no.of duplicated samples:", dc)
if dc > 0:
    df.drop_duplicates(inplace=True)
    print("all duplicate samples were deleted")

print("statistics of the dataset:")
print(df.describe())

print("here is the heatmap of the correlation matrix:")
sns.heatmap(df[num_col].corr(), annot=True)
plt.show()


# Data splitting
x = df.drop(target, axis=1)
y = df[target]
xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.2, random_state=42)
print("x_train shape:", xtr.shape)
print("x_test shape:", xte.shape)
print("y_train shape:", ytr.shape)
print("y_test shape:", yte.shape)

# Encoding
oe = None
if cat_col:
    oe = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    xtr[cat_col] = oe.fit_transform(xtr[cat_col])
    xte[cat_col] = oe.transform(xte[cat_col])

# Scaling
if num_col:
    ss = StandardScaler()
    xtr[num_col] = ss.fit_transform(xtr[num_col])
    xte[num_col] = ss.transform(xte[num_col])

# Detecting problem type
if df[target].dtype == 'object':
    problem = "classification"
elif df[target].nunique() < 10:
    problem = "classification"
else:
    problem = "regression"
print("problem type:", problem)

if problem == "classification":
    # knn
    n = math.floor(math.sqrt(len(y)))
    if n % 2 == 0:
        n = n + 1
    kn = KNeighborsClassifier(n_neighbors=n)
    kn.fit(xtr, ytr)
    knpred = kn.predict(xte)

    # svm
    sv = SVC(kernel="linear")
    sv.fit(xtr, ytr)
    svpred = sv.predict(xte)

    # decision tree
    dtc = DecisionTreeClassifier(criterion='gini', max_depth=15)
    dtc.fit(xtr, ytr)
    dtcpred = dtc.predict(xte)

    # random forest
    rfc = RandomForestClassifier(n_estimators=100, max_depth=15)
    rfc.fit(xtr, ytr)
    rfcpred = rfc.predict(xte)

    # gaussian
    gn = GaussianNB()
    gn.fit(xtr, ytr)
    gnpred = gn.predict(xte)

    # logistic
    lor = LogisticRegression(max_iter=1000)
    lor.fit(xtr, ytr)
    lorpred = lor.predict(xte)
else:
    # linear
    lr = LinearRegression()
    lr.fit(xtr, ytr)
    lrpred = lr.predict(xte)

    # decision tree
    dtr = DecisionTreeRegressor(criterion='squared_error', max_depth=15)
    dtr.fit(xtr, ytr)
    dtrpred = dtr.predict(xte)

    # random forest
    rfr = RandomForestRegressor(n_estimators=100, max_depth=15)
    rfr.fit(xtr, ytr)
    rfrpred = rfr.predict(xte)

# Evaluation
print("evaluation of different models:")
if problem == "classification":
    # Check if target is binary or multiclass
    is_multiclass = yte.nunique() > 2
    avg = 'weighted' if is_multiclass else 'binary'

    ev = pd.DataFrame({
        "model": ["knn", "svm", "decision tree cl", "random forest cl", "gaussian", "logistic"],
        "accuracy": [
            metrics.accuracy_score(yte, knpred),
            metrics.accuracy_score(yte, svpred),
            metrics.accuracy_score(yte, dtcpred),
            metrics.accuracy_score(yte, rfcpred),
            metrics.accuracy_score(yte, gnpred),
            metrics.accuracy_score(yte, lorpred)
        ],
        "f1 score": [
            metrics.f1_score(yte, knpred, average=avg),
            metrics.f1_score(yte, svpred, average=avg),
            metrics.f1_score(yte, dtcpred, average=avg),
            metrics.f1_score(yte, rfcpred, average=avg),
            metrics.f1_score(yte, gnpred, average=avg),
            metrics.f1_score(yte, lorpred, average=avg)
        ],
        "precision_score": [
            metrics.precision_score(yte, knpred, average=avg),
            metrics.precision_score(yte, svpred, average=avg),
            metrics.precision_score(yte, dtcpred, average=avg),
            metrics.precision_score(yte, rfcpred, average=avg),
            metrics.precision_score(yte, gnpred, average=avg),
            metrics.precision_score(yte, lorpred, average=avg)
        ],
        "recall_score": [
            metrics.recall_score(yte, knpred, average=avg),
            metrics.recall_score(yte, svpred, average=avg),
            metrics.recall_score(yte, dtcpred, average=avg),
            metrics.recall_score(yte, rfcpred, average=avg),
            metrics.recall_score(yte, gnpred, average=avg),
            metrics.recall_score(yte, lorpred, average=avg)
        ]
    })
    print("here is the comparison table of the models:")
    print(ev)

    best_acc_idx = ev["accuracy"].idxmax()
    print("Highest Accuracy model:", ev.loc[best_acc_idx, "model"])
    print("Highest F1 score model:", ev.loc[ev['f1 score'].idxmax(), 'model'])
    print("Highest Precision score model:", ev.loc[ev['precision_score'].idxmax(), 'model'])
    print("Highest Recall score model:", ev.loc[ev['recall_score'].idxmax(), 'model'])
    
    best_model = ev.loc[best_acc_idx, "model"]
else:
    ev = pd.DataFrame({
        "model": ["linear", "decision tree reg", "random forest reg"],
        "r2 score": [
            metrics.r2_score(yte, lrpred),
            metrics.r2_score(yte, dtrpred),
            metrics.r2_score(yte, rfrpred)
        ],
        "mean absolute error": [
            metrics.mean_absolute_error(yte, lrpred),
            metrics.mean_absolute_error(yte, dtrpred),
            metrics.mean_absolute_error(yte, rfrpred)
        ],
        "mean squared error": [
            metrics.mean_squared_error(yte, lrpred),
            metrics.mean_squared_error(yte, dtrpred),
            metrics.mean_squared_error(yte, rfrpred)
        ],
        "root mean squared error": [
            math.sqrt(metrics.mean_squared_error(yte, lrpred)),
            math.sqrt(metrics.mean_squared_error(yte, dtrpred)),
            math.sqrt(metrics.mean_squared_error(yte, rfrpred))
        ]
    })
    print("here is the comparison table of the models:")
    print(ev)

    best_r2_idx = ev["r2 score"].idxmax()
    print("Highest R2 score model:", ev.loc[best_r2_idx, "model"])
    print("Lowest Mean absolute error model:", ev.loc[ev['mean absolute error'].idxmin(), 'model'])
    print("Lowest Mean squared error model:", ev.loc[ev['mean squared error'].idxmin(), 'model'])
    print("Lowest Root mean squared error model:", ev.loc[ev['root mean squared error'].idxmin(), 'model'])
    
    best_model = ev.loc[best_r2_idx, "model"]

print("best model:", best_model)

# Assigning base model reference
match best_model:
    case "knn": model = kn
    case "svm": model = sv
    case "decision tree cl": model = dtc
    case "random forest cl": model = rfc
    case "gaussian": model = gn
    case "logistic": model = lor
    case "linear": model = lr
    case "decision tree reg": model = dtr
    case "random forest reg": model = rfr
    case _:
        print("no model found")
        model = None

# Defining parameter grids for GridSearchCV
param_grids = {
    "knn": {
        "n_neighbors": [3, 5, 7, 9, 11],
        "weights": ["uniform", "distance"],
        "metric": ["euclidean", "manhattan"]
    },
    "svm": {
        "C": [0.1, 1, 10, 100],
        "kernel": ["linear", "rbf"]
    },
    "decision tree cl": {
        "criterion": ["gini", "entropy"],
        "max_depth": [5, 10, 15, None],
        "min_samples_split": [2, 5, 10]
    },
    "random forest cl": {
        "n_estimators": [50, 100, 200],
        "max_depth": [10, 15, None],
        "min_samples_split": [2, 5, 10]
    },
    "gaussian": {},
    "logistic": {
        "C": [0.01, 0.1, 1, 10, 100],
        "solver": ["liblinear", "lbfgs"]
    },
    "linear": {},
    "decision tree reg": {
        "criterion": ["squared_error", "absolute_error"],
        "max_depth": [5, 10, 15, None],
        "min_samples_split": [2, 5, 10]
    },
    "random forest reg": {
        "n_estimators": [50, 100, 200],
        "max_depth": [10, 15, None],
        "min_samples_split": [2, 5, 10]
    }
}

# Apply GridSearchCV on the selected best model
if model is not None and best_model in param_grids and param_grids[best_model]:
    print(f"\n--- Tuning {best_model} with GridSearchCV ---")
    scoring_metric = 'accuracy' if problem == 'classification' else 'r2'
    
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grids[best_model],
        cv=5,
        scoring=scoring_metric,
        n_jobs=-1
    )
    grid_search.fit(xtr, ytr)
    
    print("Best Parameters:", grid_search.best_params_)
    print(f"Best CV {scoring_metric.upper()} Score: {grid_search.best_score_:.4f}")
    
    final_model = grid_search.best_estimator_
else:
    print(f"\nNo hyperparameter grid defined for {best_model} (or tuning is not needed).")
    final_model = model

# Cross validation of the final model (on training data)
if final_model is not None:
    scores = cross_val_score(final_model, xtr, ytr, cv=5)
    print("\n--- Final Model Cross-Validation ---")
    print("Cross validation scores:", scores)
    print("mean cross validation score:", scores.mean())
    print("standard deviation of cross validation scores:", scores.std())
# Visualisation
print("visualisations of the dataset:")
for c in num_col:
    sns.histplot(df[c])
    plt.show()
for c in cat_col:
    sns.countplot(x=df[c])
    plt.show()

# Save the final tuned model and encoder
joblib.dump(final_model, "model1.joblib")
if oe is not None:
    joblib.dump(oe, "encoder1.joblib")
print("\nModel and encoder saved successfully!")
