import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Memuat dataset
data = load_breast_cancer()
X, y = data.data, data.target

# 2. Membagi data latih (80%) dan data uji (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Melatih model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. Evaluasi performa (Cek Overfitting vs Good Fit)
train_acc = accuracy_score(y_train, model.predict(X_train))
y_pred = model.predict(X_test)
test_acc = accuracy_score(y_test, y_pred)

print(f"Akurasi Data Latih : {train_acc:.4f}")
print(f"Akurasi Data Uji   : {test_acc:.4f}\n")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=data.target_names))

# 5. Menyimpan model (Serialisasi)
joblib.dump(model, "model_kanker.joblib")
print("Model berhasil disimpan ke 'model_kanker.joblib'")
