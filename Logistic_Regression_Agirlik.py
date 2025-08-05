# 0. Gerekli kütüphaneler
import pandas as pd
import numpy as np

from tkinter import Tk
from tkinter.filedialog import askopenfilename

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, roc_auc_score
)
import matplotlib.pyplot as plt

# 1. Veriyi yükleme – kullanıcıdan dosya seçmesini iste
root = Tk(); root.withdraw()
file_path = askopenfilename(title="Lütfen Excel dosyanızı seçin",
                            filetypes=[("Excel dosyaları", "*.xlsx *.xls")])
df = pd.read_excel(file_path, sheet_name=0)

# 1.a. Hedef sütun adı ve benzersiz değerler
target_col = 'Green_Spaces'
print("Hedef sütun değerleri:", df[target_col].unique())

# 1.b. Kategorileri sayısala çevirme
green_class = {
    "Kategori1": 1,
    "Kategori2": 2,
    "Kategori3": 3,
    # …diğer sınıflar
}
df = df.replace({target_col: green_class})

# 2. Özellik ve hedef belirleme
X = df.drop(columns=[target_col])
y = df[target_col]

# 3. Eksik değer kontrolü
X = X.dropna()
y = y.loc[X.index]

# 4. Eğitim/test setine ayırma (%20 test, sınıf dağılımını koruyarak)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Özellikleri ölçeklendirme
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# 6. Modeli tanımlama ve eğitme
logreg = LogisticRegression(solver='liblinear', random_state=42)
logreg.fit(X_train_scaled, y_train)

# 7. Tahmin ve performans raporu
y_pred = logreg.predict(X_test_scaled)
print(classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Test seti doğruluk (accuracy):", logreg.score(X_test_scaled, y_test))

# 8. Multiclass ROC ve AUC hesaplama

# 8.a. Etiketleri ikili formata çevir
classes = np.unique(y_train)
y_test_bin = label_binarize(y_test, classes=classes)
n_classes = y_test_bin.shape[1]

# 8.b. Olasılık tahminleri (sınıf başına)
y_score = logreg.predict_proba(X_test_scaled)

# 8.c. Her sınıf için ROC eğrisi ve AUC
fpr = dict(); tpr = dict(); roc_auc = dict()
for i, cls in enumerate(classes):
    fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
    roc_auc[i] = roc_auc_score(y_test_bin[:, i], y_score[:, i])

# 8.d. Eğrileri çiz
plt.figure()
for i, cls in enumerate(classes):
    plt.plot(fpr[i], tpr[i],
             label=f"Sınıf {cls} (AUC = {roc_auc[i]:.2f})")
plt.plot([0, 1], [0, 1], 'k--', label='Rastgele')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Çok Sınıflı ROC Eğrileri")
plt.legend(loc="lower right")
plt.show()

# 8.e. Makro-ort. ROC AUC
macro_auc = roc_auc_score(y_test_bin, y_score,
                          average='macro', multi_class='ovr')
print("Makro Ortalama ROC AUC:", macro_auc)

# 9. Katsayıların çıkarılması ve normalize edilerek ağırlığa dönüştürülmesi
coefs     = logreg.coef_[0]
abs_coefs = np.abs(coefs)
weights   = abs_coefs / abs_coefs.sum()

weights_df = pd.DataFrame({
    'Kriter':         X.columns,
    'Katsayı':        coefs,
    'Mutlak Katsayı': abs_coefs,
    'Norm. Ağırlık':  weights
})
weights_df['Ağırlık (%)'] = weights_df['Norm. Ağırlık'] * 100

print("\nKriter Ağırlıkları:\n",
      weights_df.sort_values('Norm. Ağırlık', ascending=False))
