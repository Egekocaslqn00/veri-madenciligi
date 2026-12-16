"""Iris veri seti üzerinde temel bir veri madenciliği sınıflandırma örneği."""

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    iris = load_iris(as_frame=True)
    data = iris.frame
    data["species"] = data["target"].map(dict(enumerate(iris.target_names)))

    print("=== Veri setine genel bakış ===")
    print(f"Gözlem sayısı: {len(data)}")
    print(f"Özellikler: {', '.join(iris.feature_names)}")
    print("\nİlk 5 satır:")
    print(data.head().to_string(index=False))

    X = data[iris.feature_names]
    y = data["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("\n=== Model değerlendirmesi ===")
    print(f"Doğruluk: {accuracy_score(y_test, predictions):.2%}")
    print("\nSınıflandırma raporu:")
    print(classification_report(y_test, predictions, target_names=iris.target_names))
    print("Karmaşıklık matrisi (satırlar: gerçek, sütunlar: tahmin):")
    print(confusion_matrix(y_test, predictions))


if __name__ == "__main__":
    main()
