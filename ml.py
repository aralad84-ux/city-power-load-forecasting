import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram
from sklearn.model_selection import train_test_split, cross_val_score, cross_validate, KFold
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import BaggingClassifier
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, roc_curve, auc, confusion_matrix

# ================= 1) Introduction =================
dataset = pd.read_csv("power.csv")
dataset["DateTime"] = pd.to_datetime(dataset["DateTime"])
dataset["power"] = dataset.iloc[:, 6:9].sum(axis=1) / 1000          # مگاوات
data = dataset.set_index("DateTime")[["Temperature", "Humidity", "Wind Speed", "power"]]
data = data.resample("60min").mean().dropna()
data["month"], data["weekday"], data["hour"] = data.index.month, data.index.weekday, data.index.hour
data["yesterday"] = data["power"].shift(24)                          # همین ساعت دیروز
data["last_week"] = data["power"].shift(168)                         # همین ساعت هفته قبل
data = data.dropna()
data["date"] = data.index.date
days = data.pivot_table(index="date", columns="hour", values="power").dropna()
data = data[data["date"].isin(days.index)].copy()
train_days, test_days = train_test_split(days.index.values, test_size=0.2, random_state=42)
is_train = days.index.isin(train_days)

plt.figure("introduction", figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(days.mean(axis=1).values)
plt.title("Daily average load (MW)")
plt.subplot(1, 2, 2)
plt.plot(days.mean(axis=0))
plt.title("Average load by hour (MW)")
plt.savefig("fig_intro.png")

# ================= 2) Clustering =================
summary = np.column_stack([days.mean(axis=1), days.max(axis=1)])     # میانگین و اوج هر روز
st = StandardScaler().fit(summary[is_train])
summary_s = st.transform(summary)
train_s = summary_s[is_train]
sse = [KMeans(n_clusters=k, n_init=10, random_state=42).fit(train_s).inertia_ for k in range(2, 11)]
kmeans = KMeans(n_clusters=3, n_init=10, random_state=42).fit(train_s)
rank = np.argsort(np.argsort(kmeans.cluster_centers_[:, 0]))         # 0=کم 1=متوسط 2=پرمصرف
true_type = rank[kmeans.predict(summary_s)]
profiles = np.array([days.values[is_train & (true_type == c)].mean(axis=0) for c in range(3)])

plt.figure("clustering", figsize=(15, 9))
plt.subplot(2, 3, 1)
plt.plot(range(2, 11), sse, marker="o")
plt.title("Elbow Method (SSE)")
others = [("KMeans", true_type[is_train]),
          ("Agglomerative", AgglomerativeClustering(n_clusters=3).fit(train_s).labels_),
          ("DBSCAN", DBSCAN(eps=0.35, min_samples=4).fit(train_s).labels_)]
for i, (name, labels) in enumerate(others, start=2):
    plt.subplot(2, 3, i)
    plt.scatter(summary[is_train, 0], summary[is_train, 1], c=labels)
    plt.xlabel("daily average MW")
    plt.ylabel("daily peak MW")
    plt.title(name)
tree = AgglomerativeClustering(distance_threshold=0, n_clusters=None).fit(train_s)
counts = np.zeros(tree.children_.shape[0])
n_samples = len(tree.labels_)
for i, merge in enumerate(tree.children_):
    counts[i] = sum(1 if c < n_samples else counts[c - n_samples] for c in merge)
plt.subplot(2, 3, 5)
dendrogram(np.column_stack([tree.children_, tree.distances_, counts]).astype(float),
           truncate_mode="level", p=4, no_labels=True)
plt.title("Dendrogram")
plt.subplot(2, 3, 6)
for c, name in enumerate(["low", "medium", "high"]):
    plt.plot(profiles[c], label=name)
plt.legend()
plt.title("Profile of each day type")
plt.tight_layout()
plt.savefig("fig_clustering.png")

# ======= 3) Classification + Ensemble  =======
info = data.groupby("date").agg(
    month=("month", "first"), weekday=("weekday", "first"), temp=("Temperature", "mean"),
    temp_max=("Temperature", "max"), humidity=("Humidity", "mean"), wind=("Wind Speed", "mean"),
    y_mean=("yesterday", "mean"), y_max=("yesterday", "max"))
kf = KFold(n_splits=5, shuffle=True, random_state=42)


def choose_depth(X, Y, title, place):

    depths, train_s, valid_s = range(2, 15), [], []
    for depth in depths:
        model = BaggingClassifier(estimator=DecisionTreeClassifier(max_depth=depth),
                                  n_estimators=30, random_state=42)
        res = cross_validate(model, X, Y, cv=kf, return_train_score=True)
        train_s.append(res["train_score"].mean())
        valid_s.append(res["test_score"].mean())
    best_depth = next(d for d, v in zip(depths, valid_s) if v >= max(valid_s) - 0.01)
    plt.figure("overfitting", figsize=(15, 4))
    plt.subplot(1, 3, place)
    plt.plot(depths, train_s, marker="o", label="train")
    plt.plot(depths, valid_s, marker="o", label="validation")
    plt.axvline(best_depth, color="gray", linestyle="--")
    plt.xlabel("max_depth")
    plt.title(title)
    plt.legend()
    return best_depth


day_depth = choose_depth(info.values[is_train], true_type[is_train], "Day-type classifier", 1)
day_clf = BaggingClassifier(estimator=DecisionTreeClassifier(max_depth=day_depth),
                            n_estimators=50, random_state=42)
day_clf.fit(info.values[is_train], true_type[is_train])
pred_type = day_clf.predict(info.values)
type_acc = accuracy_score(true_type[~is_train], pred_type[~is_train])

# ================= 4) Regression  =================
data["day_type"] = data["date"].map(dict(zip(days.index, pred_type)))
data["type_profile"] = profiles[data["day_type"], data["hour"]]

features = ["weekday", "hour", "Temperature", "Humidity", "Wind Speed",
            "yesterday", "last_week", "type_profile"]
tr = data["date"].isin(train_days)
x_train, x_test = data.loc[tr, features].values, data.loc[~tr, features].values
y_train, y_test = data.loc[tr, "power"].values, data.loc[~tr, "power"].values
kf = KFold(n_splits=5, shuffle=True, random_state=42)
best = -np.inf
for d in [1, 2]:
    for model in [LinearRegression(), KNeighborsRegressor(), DecisionTreeRegressor(random_state=42)]:
        pipe = Pipeline([("scaler", StandardScaler()), ("poly", PolynomialFeatures(degree=d)),
                         ("model", model)])
        score = cross_val_score(pipe, x_train, y_train, cv=kf).mean()
        if score > best:
            best, reg, reg_name = score, pipe, f"{type(model).__name__} degree {d}"
reg.fit(x_train, y_train)
yhat = reg.pswredict(x_test)
r2, rmse = r2_score(y_test, yhat), np.sqrt(mean_squared_error(y_test, yhat))

plt.figure("regression", figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.scatter(y_test, yhat, s=6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
plt.title(f"Actual vs predicted, R2={r2:.3f}")
plt.subplot(1, 2, 2)
plt.plot(y_test[:96], label="actual")
plt.plot(yhat[:96], label="predicted")
plt.legend()
plt.title("4 test days")
plt.savefig("fig_regression.png")

# ====== 5) Classification + Ensemble  ======
limit = np.quantile(y_train, 0.75)
c_train, c_test = (y_train > limit).astype(int), (y_test > limit).astype(int)
scaler = StandardScaler().fit(x_train)
peak_depth = choose_depth(x_train, c_train, "Peak-hour classifier", 2)
models = {"Tree": DecisionTreeClassifier(max_depth=peak_depth, random_state=42), "KNN": KNeighborsClassifier(),
          "Logistic": LogisticRegression(), "NaiveBayes": GaussianNB()}
for name in list(models):
    models["Bag " + name] = BaggingClassifier(estimator=models[name], n_estimators=30, random_state=42)
scores = {name: cross_val_score(m, scaler.transform(x_train), c_train, cv=kf, scoring="f1").mean()
          for name, m in models.items()}
clf_name = max(scores, key=scores.get)
clf = Pipeline([("scaler", StandardScaler()), ("model", models[clf_name])]).fit(x_train, c_train)
acc = accuracy_score(c_test, clf.predict(x_test))

plt.figure("ensemble", figsize=(12, 4))
plt.bar(list(scores), list(scores.values()))
plt.ylim(min(scores.values()) - 0.05, 1)
plt.title("Single models vs Bagging (cross validation F1)")
plt.savefig("fig_ensemble.png")

plt.figure("classification", figsize=(12, 4))
plt.subplot(1, 2, 1)
matrix = confusion_matrix(c_test, clf.predict(x_test))
plt.imshow(matrix, cmap="Blues")
for i in range(2):
    for j in range(2):
        plt.text(j, i, matrix[i, j], ha="center", color="red", fontsize=16)
plt.xticks([0, 1], ["normal", "peak"])
plt.yticks([0, 1], ["normal", "peak"])
plt.title("Confusion matrix (predicted / actual)")
fpr, tpr, thresholds = roc_curve(c_test, clf.predict_proba(x_test)[:, 1])
plt.subplot(1, 2, 2)
plt.plot(fpr, tpr, color="darkorange")
plt.plot([0, 1], [0, 1], "k--")
plt.title(f"ROC, AUC={auc(fpr, tpr):.3f}")
plt.savefig("fig_classification.png")

# ========= 6) Reinforcement Learning  =========
STEP, LEVELS = 4, 5                                                  # هر پله 4 مگاوات
CHANGE = [0, STEP / 0.9, -STEP]                                      # صبر، شارژ، دشارژ


def move(level, a):
    if a == 1 and level < LEVELS - 1:
        return level + 1, a
    if a == 2 and level > 0:
        return level - 1, a
    return level, 0


rng = np.random.default_rng(42)
q = np.zeros((3, 24, LEVELS, 3))
train_values, train_types = days.values[is_train], true_type[is_train]
episodes, rewards = 60000, []
for ep in range(episodes):
    i = rng.integers(len(train_values))
    day, t, level, total = train_values[i], train_types[i], 0, 0
    epsilon = max(0.05, 1 - ep / (episodes * 0.7))
    for h in range(24):
        a = rng.integers(3) if rng.random() < epsilon else np.argmax(q[t, h, level])
        new_level, real = move(level, a)
        reward = (day[h] / 10) ** 2 - ((day[h] + CHANGE[real]) / 10) ** 2
        future = 0 if h == 23 else q[t, h + 1, new_level].max()
        q[t, h, level, a] += 0.1 * (reward + future - q[t, h, level, a])
        level, total = new_level, total + reward
    rewards.append(total)

delta, actions = np.zeros((3, 24)), np.zeros((3, 24), dtype=int)
for t in range(3):
    level = 0
    for h in range(24):
        level, actions[t, h] = move(level, np.argmax(q[t, h, level]))
        delta[t, h] = CHANGE[actions[t, h]]
test_values, test_types = days.values[~is_train], pred_type[~is_train]
reduction = np.mean(1 - (test_values + delta[test_types]).max(axis=1) / test_values.max(axis=1)) * 100

plt.figure("reinforcement", figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(pd.Series(rewards).rolling(1000).mean())
plt.title("Q-learning: average reward")
plt.subplot(1, 2, 2)
plt.plot(test_values[0], label="without battery")
plt.plot(test_values[0] + delta[test_types[0]], label="with battery")
plt.legend()
plt.title("One test day")
plt.savefig("fig_reinforcement.png")

train_s, valid_s = [], []
for d in [1, 2, 3, 4]:
    pipe = Pipeline([("scaler", StandardScaler()), ("poly", PolynomialFeatures(degree=d)),
                     ("model", LinearRegression())])
    res = cross_validate(pipe, x_train, y_train, cv=kf, return_train_score=True)
    train_s.append(res["train_score"].mean())
    valid_s.append(res["test_score"].mean())
plt.figure("overfitting")
plt.subplot(1, 3, 3)
plt.plot([1, 2, 3, 4], train_s, marker="o", label="train")
plt.plot([1, 2, 3, 4], valid_s, marker="o", label="validation")
plt.xlabel("degree")
plt.title("Linear regression R2")
plt.legend()
plt.tight_layout()
plt.savefig("fig_overfit.png")


cut = int(len(data) * 0.8)
x_all, y_all = data[features].values, data["power"].values
time_model = pickle.loads(pickle.dumps(reg)).fit(x_all[:cut], y_all[:cut])

metrics = dict(type_acc=type_acc, reg_name=reg_name, r2=r2, rmse=rmse,
               base_r2=r2_score(y_test, data.loc[~tr, "yesterday"]),
               clf_name=clf_name, acc=acc, reduction=reduction)
metrics.update(train_r2=reg.score(x_train, y_train), train_acc=clf.score(x_train, c_train),
               type_train_acc=accuracy_score(true_type[is_train], pred_type[is_train]),
               chrono_r2=time_model.score(x_all[cut:], y_all[cut:]),
               chrono_base=r2_score(y_all[cut:], data["yesterday"].values[cut:]),
               day_depth=day_depth, peak_depth=peak_depth)
print(metrics)
pickle.dump(dict(data=data, info=info, features=features, profiles=profiles, day_clf=day_clf, reg=reg,
                 clf=clf, limit=limit, delta=delta, actions=actions, test_days=sorted(test_days),
                 metrics=metrics), open("myModel.sav", "wb"))
print("model save successfully....")
plt.show()
