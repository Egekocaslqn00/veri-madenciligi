"""Sentetik günlük perakende satışları için zaman serisi tahmin örneği."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

RANDOM_STATE = 42


def create_sample_data() -> pd.DataFrame:
    """Tekrar üretilebilir üç yıllık örnek günlük satış verisi oluştur."""
    rng = np.random.default_rng(RANDOM_STATE)
    dates = pd.date_range("2023-01-01", periods=3 * 365, freq="D")
    day = np.arange(len(dates))
    weekday = dates.day_of_week.to_numpy()
    promo = rng.binomial(1, 0.14, size=len(dates))
    price_index = np.clip(rng.normal(1.0, 0.045, size=len(dates)) - promo * 0.08, 0.82, 1.15)

    weekly_effect = np.select(
        [weekday == 5, weekday == 6],
        [22.0, 12.0],
        default=0.0,
    )
    yearly_effect = 28 * np.sin(2 * np.pi * day / 365.25) + 12 * np.cos(2 * np.pi * day / 365.25)
    trend = day * 0.035
    noise = rng.normal(0, 13, size=len(dates))
    sales = 180 + trend + weekly_effect + yearly_effect + promo * 48 - (price_index - 1) * 90 + noise

    return pd.DataFrame(
        {
            "date": dates,
            "promo": promo,
            "price_index": price_index.round(3),
            "sales": np.maximum(0, np.round(sales)).astype(int),
        }
    )


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    """Takvim, kampanya, fiyat, gecikme ve geçmiş ortalama özellikleri ekle."""
    frame = data.copy()
    frame["weekday"] = frame["date"].dt.day_of_week
    frame["month"] = frame["date"].dt.month
    frame["day_of_year"] = frame["date"].dt.day_of_year
    frame["year_sin"] = np.sin(2 * np.pi * frame["day_of_year"] / 365.25)
    frame["year_cos"] = np.cos(2 * np.pi * frame["day_of_year"] / 365.25)

    for lag in (1, 7, 14, 28):
        frame[f"sales_lag_{lag}"] = frame["sales"].shift(lag)
    prior_sales = frame["sales"].shift(1)
    frame["sales_rolling_mean_7"] = prior_sales.rolling(7).mean()
    frame["sales_rolling_mean_28"] = prior_sales.rolling(28).mean()
    return frame.dropna().reset_index(drop=True)


def build_searches() -> list[tuple[str, object, dict]]:
    """Tahmin modelleri ve denenmesi gereken hiperparametreleri tanımla."""
    return [
        (
            "Random Forest",
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1),
            {
                "n_estimators": [150],
                "max_depth": [8, None],
                "min_samples_leaf": [1, 3],
            },
        ),
        (
            "HistGradientBoosting",
            HistGradientBoostingRegressor(random_state=RANDOM_STATE, early_stopping=False),
            {
                "max_iter": [100, 200],
                "learning_rate": [0.05, 0.1],
                "max_leaf_nodes": [15],
            },
        ),
    ]


def calculate_metrics(actual: pd.Series, forecast: np.ndarray) -> dict[str, float]:
    return {
        "MAE": mean_absolute_error(actual, forecast),
        "RMSE": np.sqrt(mean_squared_error(actual, forecast)),
        "MAPE_percent": mean_absolute_percentage_error(actual, forecast) * 100,
    }


def main() -> None:
    raw_data = create_sample_data()
    data = add_features(raw_data)
    feature_columns = [
        "promo",
        "price_index",
        "weekday",
        "month",
        "year_sin",
        "year_cos",
        "sales_lag_1",
        "sales_lag_7",
        "sales_lag_14",
        "sales_lag_28",
        "sales_rolling_mean_7",
        "sales_rolling_mean_28",
    ]
    X = data[feature_columns]
    y = data["sales"]

    split_index = int(len(data) * 0.80)
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]
    test_dates = data["date"].iloc[split_index:]

    print("=== Günlük satış verisi ===")
    print(f"Gözlem: {len(data)} gün | Özellik: {len(feature_columns)}")
    print(f"Eğitim dönemi: {data['date'].iloc[0].date()} – {data['date'].iloc[split_index - 1].date()}")
    print(f"Test dönemi:   {test_dates.iloc[0].date()} – {test_dates.iloc[-1].date()}")
    print("Not: Örnek veriler simüle edilmiştir; gerçek bir işletmenin satış kayıtları değildir.")

    time_cv = TimeSeriesSplit(n_splits=5)
    searches = []
    for name, estimator, parameters in build_searches():
        search = GridSearchCV(
            estimator=estimator,
            param_grid=parameters,
            scoring="neg_mean_absolute_error",
            cv=time_cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        searches.append(
            {
                "model": name,
                "cv_mae": -search.best_score_,
                "best_params": search.best_params_,
                "estimator": search.best_estimator_,
            }
        )

    print("\n=== Zaman sıralı çapraz doğrulama (5 bölme) ===")
    for result in sorted(searches, key=lambda item: item["cv_mae"]):
        print(f"{result['model']}: ortalama MAE={result['cv_mae']:.2f}; ayarlar={result['best_params']}")

    rows = []
    # Basit kıyas noktaları: son günün satışı ve geçen haftanın aynı gününün satışı.
    baselines = {
        "Naif (önceki gün)": X_test["sales_lag_1"].to_numpy(),
        "Mevsimsel naif (önceki hafta)": X_test["sales_lag_7"].to_numpy(),
    }
    for name, forecast in baselines.items():
        rows.append({"model": name, **calculate_metrics(y_test, forecast)})

    best = min(searches, key=lambda item: item["cv_mae"])
    predictions = best["estimator"].predict(X_test)
    rows.append({"model": best["model"], **calculate_metrics(y_test, predictions)})
    comparison = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)

    print("\n=== Test dönemi sonuçları (daha düşük hata daha iyidir) ===")
    print(comparison.to_string(index=False, formatters={
        "MAE": "{:.2f}".format,
        "RMSE": "{:.2f}".format,
        "MAPE_percent": "{:.2f}%".format,
    }))
    print(f"\nÇapraz doğrulamaya göre seçilen model: {best['model']}")

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)
    comparison.to_csv(output_dir / "model_comparison.csv", index=False)
    pd.DataFrame(
        {
            "date": test_dates.to_numpy(),
            "actual_sales": y_test.to_numpy(),
            "forecast": np.round(predictions, 1),
            "naive_previous_day": X_test["sales_lag_1"].to_numpy(),
            "seasonal_naive_previous_week": X_test["sales_lag_7"].to_numpy(),
        }
    ).to_csv(output_dir / "test_predictions.csv", index=False)
    raw_data.to_csv(output_dir / "synthetic_daily_sales.csv", index=False)
    print(f"Sonuçlar ve sentetik örnek veri `{output_dir}/` klasörüne kaydedildi.")


if __name__ == "__main__":
    main()
