import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import platform
import sklearn
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

# ================== THÔNG TIN HỆ THỐNG ==================
print("===== THÔNG TIN HỆ THỐNG =====")
print(f"Python version: {platform.python_version()}")
print(f"scikit-learn version: {sklearn.__version__}")
print("================================\n")

# ================== CẤU HÌNH SEED ==================
SEEDS = [42, 123, 999]  # có thể thêm nếu cần
all_results = []

start_all = time.time()

for seed in SEEDS:
    print("=" * 50)
    print(f"🔹 BẮT ĐẦU LẦN CHẠY VỚI SEED = {seed}")
    print("=" * 50)

    start_time = time.time()

    # ================== ĐỌC DỮ LIỆU ==================
    data = pd.read_csv(r"D:\BaoCaoTotNghiep\data.csv")
    data = data.drop(columns=["id", "Unnamed: 32"], errors="ignore")

    X = data.drop("diagnosis", axis=1)
    y = data["diagnosis"].map({'M': 1, 'B': 0})

    print("Kích thước dữ liệu:", X.shape)
    print("Số lượng nhãn:\n", y.value_counts(), "\n")

    # ================== CẤU HÌNH MÔ HÌNH ==================
    models = {
        "SVM": {
            "model": SVC(),
            "params": {
                "clf__C": [0.1, 1, 10],
                "clf__kernel": ["linear", "rbf"],
                "clf__gamma": ["scale", "auto"]
            }
        },
        "RandomForest": {
            "model": RandomForestClassifier(),
            "params": {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [None, 5, 10],
                "clf__min_samples_split": [2, 5]
            }
        },
        "DecisionTree": {
            "model": DecisionTreeClassifier(),
            "params": {
                "clf__criterion": ["gini", "entropy"],
                "clf__max_depth": [None, 5, 10, 15],
                "clf__min_samples_split": [2, 5, 10]
            }
        },
        "KNN": {
            "model": KNeighborsClassifier(),
            "params": {
                "clf__n_neighbors": [3, 5, 7],
                "clf__weights": ["uniform", "distance"]
            }
        }
    }

    # ================== NESTED CROSS VALIDATION ==================
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    results = []

    for model_name, cfg in models.items():
        print(f"Đang huấn luyện mô hình: {model_name}")
        acc_scores, prec_scores, rec_scores, f1_scores = [], [], [], []
        best_params_list = []

        for train_idx, test_idx in outer_cv.split(X, y):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('clf', cfg["model"])
            ])

            inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
            grid_search = GridSearchCV(
                estimator=pipeline,
                param_grid=cfg["params"],
                scoring='f1',
                cv=inner_cv,
                n_jobs=-1
            )

            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
            best_params_list.append(grid_search.best_params_)

            y_pred = best_model.predict(X_test)
            acc_scores.append(accuracy_score(y_test, y_pred))
            prec_scores.append(precision_score(y_test, y_pred))
            rec_scores.append(recall_score(y_test, y_pred))
            f1_scores.append(f1_score(y_test, y_pred))

        results.append({
            "Seed": seed,
            "Model": model_name,
            "Accuracy_mean": np.mean(acc_scores),
            "Accuracy_std": np.std(acc_scores),
            "Precision_mean": np.mean(prec_scores),
            "Precision_std": np.std(prec_scores),
            "Recall_mean": np.mean(rec_scores),
            "Recall_std": np.std(rec_scores),
            "F1_mean": np.mean(f1_scores),
            "F1_std": np.std(f1_scores),
            "Best_params": best_params_list
        })

    # ================== LƯU KẾT QUẢ MỖI LẦN ==================
    results_df = pd.DataFrame(results)
    results_df.to_csv(f"results_seed_{seed}.csv", index=False)
    print(f"\n✅ Kết quả của seed {seed} đã lưu vào file results_seed_{seed}.csv\n")
    print(results_df)

    all_results.append(results_df)

    # ================== VẼ BIỂU ĐỒ RIÊNG CHO SEED ==================
    plt.figure(figsize=(14, 8))
    metrics = ["Accuracy_mean", "Precision_mean", "Recall_mean", "F1_mean"]
    titles = ["Accuracy", "Precision", "Recall", "F1-Score"]

    for i, metric in enumerate(metrics):
        plt.subplot(2, 2, i + 1)
        sns.barplot(x="Model", y=metric, data=results_df, palette="viridis")
        plt.title(f"{titles[i]} (Seed={seed})")
        plt.ylim(0, 1)
        plt.ylabel(titles[i])
        plt.xlabel("Mô hình")

    plt.suptitle(f"🔹 Kết quả đánh giá mô hình - Seed = {seed}", fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

    end_time = time.time()
    print(f"⏱️ Thời gian chạy seed {seed}: {end_time - start_time:.2f} giây\n")

# ================== GỘP TẤT CẢ KẾT QUẢ ==================
final_df = pd.concat(all_results, ignore_index=True)
final_df.to_csv("results_all_seeds.csv", index=False)
print("📁 Toàn bộ kết quả đã lưu vào: results_all_seeds.csv")

# ================== GHI LOG ==================
end_all = time.time()
print(f"\nTổng thời gian toàn bộ quá trình: {end_all - start_all:.2f} giây")
print("✅ Hoàn thành huấn luyện và đánh giá tất cả mô hình trên các seeds!")
# ================== VẼ ROC – PR – CALIBRATION (SAU TẤT CẢ SEEDS) ==================
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve, auc, precision_recall_curve

print("\n🔍 TIẾN HÀNH VẼ ROC – PR – CALIBRATION SAU KHI HOÀN THÀNH TẤT CẢ SEEDS\n")

# Fit lại mô hình một lần duy nhất cho toàn bộ dữ liệu
final_models = {
    "SVM": SVC(probability=True, **{"C":1, "kernel":"rbf", "gamma":"scale"}),
    "RandomForest": RandomForestClassifier(),
    "DecisionTree": DecisionTreeClassifier(),
    "KNN": KNeighborsClassifier()
}

X_full = X
y_full = y

plt.figure(figsize=(18, 5))
plt.suptitle("ROC Curve – PR Curve – Calibration Curve (Tổng hợp tất cả seeds)", fontsize=16, fontweight="bold")

# ------------------------ ROC CURVE ------------------------
plt.subplot(1, 3, 1)
for name, model in final_models.items():
    model.fit(X_full, y_full)
    y_prob = model.predict_proba(X_full)[:, 1]
    fpr, tpr, _ = roc_curve(y_full, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.3f})")

plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()

# ------------------------ PR CURVE ------------------------
plt.subplot(1, 3, 2)
for name, model in final_models.items():
    model.fit(X_full, y_full)
    y_prob = model.predict_proba(X_full)[:, 1]
    precision, recall, _ = precision_recall_curve(y_full, y_prob)
    plt.plot(recall, precision, label=name)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision–Recall Curve")
plt.legend()

# ------------------------ CALIBRATION CURVE ------------------------
plt.subplot(1, 3, 3)
for name, model in final_models.items():
    model.fit(X_full, y_full)
    y_prob = model.predict_proba(X_full)[:, 1]
    prob_true, prob_pred = calibration_curve(y_full, y_prob, n_bins=10)
    plt.plot(prob_pred, prob_true, marker="o", label=name)

plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.xlabel("Predicted Probability")
plt.ylabel("True Probability")
plt.title("Calibration Curve")
plt.legend()

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

print("🎉 Đã hoàn tất vẽ 3 biểu đồ chuẩn y tế!")
# ================== BẢNG KẾT QUẢ TRUNG BÌNH SAU 3 SEEDS ==================
print("\n📊 BẢNG ĐỊNH LƯỢNG TRUNG BÌNH SAU 3 LẦN CHẠY SEED\n")

summary_df = final_df.groupby("Model").agg({
    "Accuracy_mean": ["mean", "std"],
    "Precision_mean": ["mean", "std"],
    "Recall_mean": ["mean", "std"],
    "F1_mean": ["mean", "std"]
})

summary_df.columns = [
    "Accuracy_avg", "Accuracy_std",
    "Precision_avg", "Precision_std",
    "Recall_avg", "Recall_std",
    "F1_avg", "F1_std"
]

print(summary_df)
summary_df.to_csv("summary_results_avg.csv")

print("\n📁 Đã lưu bảng kết quả trung bình vào: summary_results_avg.csv")
