"""Synthetic price book and purchase log with planted anomalies and known ground truth.

Used by the evals (precision and recall of each check, runtime at scale) and as demo data.
Column names deliberately differ from the original sample files so the column mapper is
exercised too.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# category -> [(item name, unit price, typical quantity per order)]
CATALOG: dict[str, list[tuple[str, float, int]]] = {
    "Lumber & Framing": [("2x4x10 lumber", 420, 60), ("2x4x14 lumber", 560, 40), ("4x4x10 lumber", 890, 20),
                         ("Plywood 18mm", 1450, 25), ("OSB sheathing", 980, 30), ("2x6 stud", 610, 50),
                         ("Floor joist 2x10", 1320, 16), ("Laminated beam", 5400, 4)],
    "Drywall & Insulation": [("Drywall sheet 12.5mm", 520, 40), ("Gypsum board moisture resistant", 690, 25),
                             ("Glass wool insulation roll", 1850, 12), ("Joint compound 20kg", 760, 10),
                             ("Wall putty 40kg", 940, 15), ("POP bag", 330, 30), ("Plaster 25kg", 410, 20),
                             ("Rockwool slab", 2200, 8)],
    "Concrete & Masonry": [("Ready mix M25 per m3", 5600, 6), ("Cement OPC 53 bag", 390, 120),
                           ("Concrete block 8in", 48, 600), ("Red brick", 9, 3000), ("TMT bar 12mm", 68, 900),
                           ("River sand per ton", 1900, 10), ("Tile grout 5kg", 420, 12), ("Mortar mix 40kg", 350, 40)],
    "Plumbing": [("PVC pipe 1in", 260, 30), ("CPVC pipe 3/4in", 340, 30), ("Water heater 25L", 9800, 2),
                 ("Kitchen sink steel", 5200, 2), ("Faucet mixer", 3400, 4), ("Shower head", 1600, 4),
                 ("Ball valve 1in", 520, 10), ("Plumbing fittings kit", 1800, 6)],
    "Electrical": [("Copper wire 2.5 sq mm 90m", 3100, 6), ("Copper wire 4 sq mm 90m", 4900, 4),
                   ("MCB 32A", 420, 12), ("Distribution board 8 way", 3200, 2), ("Modular switch", 95, 80),
                   ("PVC conduit 25mm", 110, 60), ("LED panel light", 850, 20), ("Junction box", 60, 40)],
    "HVAC & Ventilation": [("Exhaust fan 12in", 2400, 3), ("Duct GI sheet", 1700, 10), ("Ceiling fan", 3300, 6),
                           ("Split AC 1.5 ton", 38000, 1), ("Air vent grille", 450, 12), ("Thermostat", 2900, 2),
                           ("Flexible duct 6in", 900, 8), ("Ventilation louvre", 1250, 6)],
    "Cabinets & Countertops": [("Kitchen base cabinet", 14500, 3), ("Wall cabinet", 9800, 3),
                               ("Granite countertop per sqft", 320, 60), ("Quartz countertop per sqft", 780, 40),
                               ("Bathroom vanity", 18500, 1), ("Cabinet hinge soft close", 240, 24),
                               ("Drawer channel", 380, 16), ("Pantry unit", 26000, 1)],
    "Flooring": [("Vitrified tile 2x2", 72, 400), ("Hardwood flooring per sqft", 310, 200),
                 ("Laminate flooring per sqft", 120, 300), ("Carpet roll", 8200, 2), ("Skirting tile", 55, 150),
                 ("Underlay foam", 1100, 8), ("Marble slab per sqft", 240, 150), ("Vinyl plank per sqft", 95, 250)],
    "Roofing & Siding": [("Roof shingles bundle", 2600, 12), ("Tar paper roll", 1400, 6),
                         ("Vinyl siding panel", 640, 40), ("Gutter 10ft", 780, 10), ("Flashing roll", 1150, 4),
                         ("Waterproofing membrane", 4200, 5), ("Soffit panel", 520, 20), ("Metal roof sheet", 1350, 30)],
    "Windows & Doors": [("UPVC window 4x4", 14800, 3), ("Aluminium window 3x4", 9200, 3), ("Flush door", 6400, 4),
                        ("Main door teak", 42000, 1), ("Door frame", 3800, 4), ("Glass pane 5mm per sqft", 85, 60),
                        ("Door hinge set", 320, 10), ("Window mesh", 1100, 6)],
    "Paint & Finishing": [("Interior emulsion 20L", 6200, 4), ("Exterior paint 20L", 8400, 3), ("Primer 20L", 3100, 4),
                          ("Wood varnish 4L", 1900, 3), ("Silicone sealant", 310, 12), ("Acrylic caulk", 180, 20),
                          ("Base board trim", 260, 40), ("Enamel paint 4L", 1650, 4)],
    "Hardware & Fasteners": [("Wood screws box", 340, 10), ("Wire nails 5kg", 520, 6), ("Anchor bolts pack", 690, 6),
                             ("Construction adhesive", 450, 10), ("Masking tape", 70, 30), ("Hex bolt set", 410, 8),
                             ("Wall plug pack", 150, 15), ("L bracket pack", 280, 10)],
}

SITES = ["Thane Tower A", "Mulund Villas", "Powai Office Fitout", "Navi Mumbai Warehouse", "Andheri Retail"]
DRIFT_CATEGORIES = ("Lumber & Framing", "Concrete & Masonry")
ANOMALY_TYPES = ("price_variance", "quantity_spike", "duplicate_line", "unknown_item")


@dataclass
class SyntheticData:
    prices: pd.DataFrame
    purchases: pd.DataFrame
    truth: pd.DataFrame  # line_no, injected (anomaly code or ""), drifted (bool)
    drift_from: str  # first drifted month, e.g. "2025-10"


def catalog_frame() -> pd.DataFrame:
    rows = []
    n = 1001
    for category, items in CATALOG.items():
        for name, price, qty in items:
            rows.append({"code": f"MAT-{n}", "name": name, "category": category, "price": float(price), "typical_qty": qty})
            n += 1
    return pd.DataFrame(rows)


def generate(lines: int = 20000, months: int = 12, seed: int = 7, start: str = "2025-01-01",
             rates: dict[str, float] | None = None, drift_month: int = 10, drift_factor: float = 1.9) -> SyntheticData:
    """Build a price book and `lines` purchase lines (plus planted duplicates).

    Planted anomalies (default rates): price_variance 1.5%, quantity_spike 1%, unknown_item 0.5%,
    duplicate_line 1%. From `drift_month` on, order sizes in DRIFT_CATEGORIES grow by
    `drift_factor` (a legitimate change in buying pattern, which PSI should catch and the
    line-level checks should not flag).
    """
    rng = np.random.default_rng(seed)
    rates = {"price_variance": 0.015, "quantity_spike": 0.01, "unknown_item": 0.005, "duplicate_line": 0.01, **(rates or {})}
    cat = catalog_frame()

    popularity = rng.dirichlet(np.full(len(cat), 0.8))
    idx = rng.choice(len(cat), size=lines, p=popularity)
    picked = cat.iloc[idx].reset_index(drop=True)

    first = pd.Timestamp(start)
    days = int((first + pd.DateOffset(months=months) - first).days)
    dates = first + pd.to_timedelta(np.sort(rng.integers(0, days, size=lines)), unit="D")
    month_no = (dates.year - first.year) * 12 + dates.month - first.month + 1

    qty = np.maximum(1, np.round(picked["typical_qty"].to_numpy() * rng.lognormal(0, 0.35, size=lines)))
    drifted = (month_no >= drift_month) & picked["category"].isin(DRIFT_CATEGORIES).to_numpy()
    qty = np.where(drifted, np.round(qty * drift_factor), qty)

    billed = picked["price"].to_numpy().copy()
    # Small rounding differences on some invoices (within any sensible tolerance).
    wobble = rng.random(lines) < 0.1
    billed[wobble] = np.round(billed[wobble] * rng.uniform(0.99, 1.01, wobble.sum()), 2)
    codes = picked["code"].to_numpy().astype(object)
    injected = np.array([""] * lines, dtype=object)

    order = rng.permutation(lines)
    cursor = 0

    def take(rate: float) -> np.ndarray:
        nonlocal cursor
        n = int(round(lines * rate))
        chosen = order[cursor : cursor + n]
        cursor += n
        return chosen

    pv = take(rates["price_variance"])
    billed[pv] = np.round(billed[pv] * rng.uniform(1.08, 1.45, len(pv)), 2)
    injected[pv] = "price_variance"
    qs = take(rates["quantity_spike"])
    qty[qs] = qty[qs] * rng.integers(6, 15, len(qs))
    injected[qs] = "quantity_spike"
    uk = take(rates["unknown_item"])
    codes[uk] = [f"MAT-{9000 + i}" for i in rng.integers(0, 400, len(uk))]
    injected[uk] = "unknown_item"

    sites = rng.choice(SITES, size=lines)
    # Ground truth must be unambiguous: nudge any clean line that is accidentally identical to an
    # earlier one (same item, site, day, quantity, price), so only planted copies are duplicates.
    while True:
        frame = pd.DataFrame({"d": dates, "s": sites, "c": codes, "q": qty, "b": billed})
        clash = frame.duplicated(keep="first").to_numpy() & (injected == "")
        if not clash.any():
            break
        qty[clash] += 1

    purchases = pd.DataFrame({
        "PO Date": dates.strftime("%Y-%m-%d"),
        "Site": sites,
        "Item Code": codes,
        "Item": picked["name"].to_numpy(),
        "Qty": qty.astype(int),
        "Invoice Rate": billed,
    })
    truth = pd.DataFrame({"injected": injected, "drifted": drifted})

    # Duplicates: exact copies of clean lines, placed right after the original.
    clean = np.flatnonzero(injected == "")
    dup_src = np.sort(rng.choice(clean, size=int(round(lines * rates["duplicate_line"])), replace=False))
    pieces, tpieces, prev = [], [], 0
    for i in dup_src:
        pieces += [purchases.iloc[prev : i + 1], purchases.iloc[[i]]]
        dup_truth = truth.iloc[[i]].copy()
        dup_truth["injected"] = "duplicate_line"
        tpieces += [truth.iloc[prev : i + 1], dup_truth]
        prev = i + 1
    pieces.append(purchases.iloc[prev:])
    tpieces.append(truth.iloc[prev:])
    purchases = pd.concat(pieces, ignore_index=True)
    truth = pd.concat(tpieces, ignore_index=True)
    truth.insert(0, "line_no", np.arange(1, len(truth) + 1))

    prices = pd.DataFrame({
        "Item Code": cat["code"],
        "Description": cat["name"],
        "Unit Price": cat["price"],
        "UOM": "unit",
    })
    drift_from = (first + pd.DateOffset(months=drift_month - 1)).strftime("%Y-%m")
    return SyntheticData(prices=prices, purchases=purchases, truth=truth, drift_from=drift_from)
