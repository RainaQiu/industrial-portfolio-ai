from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config.market_config import MARKET_CONFIG


def _bounded(value: float, lower: float, upper: float) -> float:
    return float(max(lower, min(upper, value)))


def generate_portfolio(n_rows: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    submarkets = list(MARKET_CONFIG.keys())
    classes = ["A", "B", "C"]
    class_weights = [0.35, 0.50, 0.15]
    rows: list[dict[str, object]] = []

    for idx in range(1, n_rows + 1):
        submarket = str(rng.choice(submarkets))
        cfg = MARKET_CONFIG[submarket]
        sqft = int(rng.lognormal(mean=12.0, sigma=0.55))
        sqft = int(np.clip(sqft, 50000, 1000000))

        market_rent = float(rng.uniform(*cfg["market_rent_range"]))
        rent_discount = float(rng.uniform(0.80, 1.03))
        rent_psf = round(market_rent * rent_discount, 2)
        market_rent_psf = round(market_rent, 2)

        base_vacancy = float(rng.beta(*cfg["vacancy_beta"]))
        wale = round(float(np.clip(rng.normal(4.0 - base_vacancy * 6.0, 1.8), 0.4, 9.5)), 2)
        vacancy_rate = round(
            _bounded(base_vacancy + max(0.0, 2.0 - wale) * 0.02, 0.0, 0.35),
            4,
        )
        occupancy = 1.0 - vacancy_rate

        building_class = str(rng.choice(classes, p=class_weights))
        clear_height_ft = int(np.clip(rng.normal(32 if building_class == "A" else 28, 4), 18, 42))
        dock_doors = int(np.clip(sqft / 12000 + rng.normal(0, 4), 4, 120))
        distance_to_port = round(float(rng.uniform(*cfg["distance_to_port_range"])), 1)
        tenant_count = int(np.clip(rng.poisson(2 if sqft < 250000 else 3) + 1, 1, 10))
        year_built = int(np.clip(rng.normal(2004 if building_class == "A" else 1994, 9), 1970, 2024))

        gross_rent = sqft * rent_psf * occupancy
        margin = 0.63 + rng.normal(0, 0.04)
        noi = round(gross_rent * np.clip(margin, 0.45, 0.78), 0)
        cap_rate = round(float(rng.uniform(*cfg["cap_rate_range"])), 4)

        rows.append(
            {
                "asset_id": f"IND-{idx:04d}",
                "name": f"{submarket} Industrial Asset {idx:04d}",
                "submarket": submarket,
                "sqft": sqft,
                "noi": noi,
                "cap_rate": cap_rate,
                "vacancy_rate": vacancy_rate,
                "wale": wale,
                "rent_psf": rent_psf,
                "market_rent_psf": market_rent_psf,
                "year_built": year_built,
                "building_class": building_class,
                "clear_height_ft": clear_height_ft,
                "dock_doors": dock_doors,
                "distance_to_port_miles": distance_to_port,
                "tenant_count": tenant_count,
                "region": cfg["region"],
            }
        )

    return pd.DataFrame(rows)


def save_portfolio_excel(df: pd.DataFrame, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(output_path, index=False)
    return output_path


if __name__ == "__main__":
    generated = generate_portfolio()
    save_portfolio_excel(generated, "data/raw/industrial_portfolio_1000.xlsx")
    print("Saved 1000-row portfolio to data/raw/industrial_portfolio_1000.xlsx")
