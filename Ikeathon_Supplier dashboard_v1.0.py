"""
Supplier Risk Scoring – End‑to‑End

Reads six CSVs from ./data, computes supplier KPIs, normalizes to 0–100 scores
(higher = better / lower risk), applies dimension weights, classifies Risk Level,
and writes two outputs suitable for BI tools:
 - data/supplier_kpis.csv
 - data/supplier_risk_score.csv

Weights (tunable):
    Delivery  = 0.30
    Quality   = 0.25
    Compliance= 0.20
    Financial = 0.15
    External  = 0.10

Risk band:
    0–40   -> High (Red)
    40–70  -> Medium (Amber)
    70–100 -> Low (Green)
"""

from __future__ import annotations
import os
import numpy as np
import pandas as pd


# ----------------------------
# Configuration / Weights
# ----------------------------
DELIVERY_WEIGHT   = 0.30
QUALITY_WEIGHT    = 0.25
COMPLIANCE_WEIGHT = 0.20
FINANCIAL_WEIGHT  = 0.15
EXTERNAL_WEIGHT   = 0.10

# Sub-weights within each dimension (sum to 1.0 per dimension)
DELIVERY_SUBWEIGHTS = {
    "OTD_Score": 0.50,         # On-Time Delivery %
    "FillRate_Score": 0.30,    # Fill Rate %
    "DelayDays_Score": 0.20,   # Avg delay days (inverted)
}

QUALITY_SUBWEIGHTS = {
    "DefectRate_Score": 0.40,        # defects per unit (inverted)
    "AuditMajor_Score": 0.30,        # count major findings (inverted)
    "CAPAOverdue_Score": 0.30,       # overdue CAPAs (inverted)
}

COMPLIANCE_SUBWEIGHTS = {
    "AuditSeverityAvg_Score": 0.50,  # avg severity (inverted)
    "CertsExpiring60d_Score": 0.30,  # expiring soon (inverted)
    "ESGIncidents_Score": 0.20,      # ESG incidents (inverted)
}

FINANCIAL_SUBWEIGHTS = {
    "AvgPaymentDelay_Score": 0.60,   # avg payment delay (inverted)
    "DisputesPerInvoice_Score": 0.40 # disputes per invoice (inverted)
}

EXTERNAL_SUBWEIGHTS = {
    "CountryRiskIndex_Score": 1/3,   # lower is better (inverted)
    "PortDelayIndex_Score":  1/3,    # lower is better (inverted)
    "FXVolatilityIndex_Score":1/3    # lower is better (inverted)
}

DATA_DIR = "data"


# ----------------------------
# Helpers
# ----------------------------
def require_file(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Required input not found: {path}\n"
            f"Ensure you've generated sample data into './data' first."
        )


def minmax_score(series: pd.Series, invert: bool = False) -> pd.Series:
    """
    Scale to 0–100. If constant or all NaN -> neutral 50.
    If invert=True, higher raw => lower score (risk factor), so we flip.
    """
    s = pd.to_numeric(series, errors="coerce")
    vmin, vmax = s.min(skipna=True), s.max(skipna=True)
    if pd.isna(vmin) or pd.isna(vmax) or vmax == vmin:
        score = pd.Series(50.0, index=series.index)
    else:
        score = (s - vmin) / (vmax - vmin) * 100.0
    if invert:
        score = 100.0 - score
    return score.fillna(50.0)


def safe_div(numer, denom):
    numer = pd.to_numeric(numer, errors="coerce")
    denom = pd.to_numeric(denom, errors="coerce")
    out = numer / denom
    return out.replace([np.inf, -np.inf], np.nan)


def risk_band(score: float) -> str:
    if pd.isna(score):
        return "Unknown"
    if score < 40:
        return "High (Red)"
    if score < 70:
        return "Medium (Amber)"
    return "Low (Green)"


# ----------------------------
# Load data
# ----------------------------
def load_inputs():
    paths = {
        "suppliers": os.path.join(DATA_DIR, "suppliers.csv"),
        "external":  os.path.join(DATA_DIR, "external.csv"),
        "delivery":  os.path.join(DATA_DIR, "delivery.csv"),
        "quality":   os.path.join(DATA_DIR, "quality.csv"),
        "compliance":os.path.join(DATA_DIR, "compliance.csv"),
        "financial": os.path.join(DATA_DIR, "financial.csv"),
    }
    for p in paths.values():
        require_file(p)

    suppliers = pd.read_csv(paths["suppliers"], dtype={"SupplierID": str})
    external  = pd.read_csv(paths["external"])
    delivery  = pd.read_csv(
        paths["delivery"],
        dtype={"SupplierID": str, "POID": str},
        parse_dates=["DueDate", "DeliveredDate"],
       
    )
    quality   = pd.read_csv(
        paths["quality"],
        dtype={"SupplierID": str},
        parse_dates=["EventDate"],
            )
    compliance = pd.read_csv(
        paths["compliance"],
        dtype={"SupplierID": str},
        parse_dates=["AuditDate", "CertExpiryDate"],
        
    )
    financial = pd.read_csv(
        paths["financial"],
        dtype={"SupplierID": str},
        parse_dates=["InvoiceDate"],
    )

    return suppliers, external, delivery, quality, compliance, financial


# ----------------------------
# KPI computations
# ----------------------------
def compute_delivery_kpis(delivery: pd.DataFrame) -> pd.DataFrame:
    if delivery.empty:
        return pd.DataFrame(columns=[
            "SupplierID","POCount","OTD_Pct","FillRate_Pct",
            "AvgDelayDays"
        ])

    df = delivery.copy()
    # Day delta (Delivered - Due). Late > 0, early < 0
    df["DelayDays"] = (df["DeliveredDate"] - df["DueDate"]).dt.days

    # On-time flag (delivered on/before due)
    df["OnTime"] = (df["DelayDays"] <= 0).astype(int)

    # In-Full flag (delivered >= ordered)
    df["InFull"] = (df["QtyDelivered"] >= df["QtyOrdered"]).astype(int)

    grp = df.groupby("SupplierID", as_index=False).agg(
        POCount=("POID", "nunique"),
        OnTime=("OnTime", "mean"),
        SumOrdered=("QtyOrdered", "sum"),
        SumDelivered=("QtyDelivered", "sum"),
        AvgDelayDays=("DelayDays", "mean"),
    )

    grp["OTD_Pct"] = (grp["OnTime"] * 100.0).round(2)
    grp["FillRate_Pct"] = safe_div(grp["SumDelivered"], grp["SumOrdered"]) * 100.0
    grp["FillRate_Pct"] = grp["FillRate_Pct"].clip(lower=0, upper=100).round(2)

    out = grp[["SupplierID", "POCount", "OTD_Pct", "FillRate_Pct", "AvgDelayDays"]]
    return out


def compute_quality_kpis(quality: pd.DataFrame) -> pd.DataFrame:
    if quality.empty:
        return pd.DataFrame(columns=[
            "SupplierID","DefectRate","AuditFindingsMajor","CAPAOverdueCount"
        ])

    grp = quality.groupby("SupplierID", as_index=False).agg(
        TotalDefects=("DefectCount", "sum"),
        TotalInspected=("UnitsInspected", "sum"),
        AuditFindingsMajor=("AuditFindingsMajor", "sum"),
        CAPAOverdueCount=("CAPAOverdueCount", "sum"),
        QualityEvents=("EventDate", "count"),
    )
    grp["DefectRate"] = safe_div(grp["TotalDefects"], grp["TotalInspected"]).fillna(0.0)
    out = grp[[
        "SupplierID","DefectRate","AuditFindingsMajor","CAPAOverdueCount"
    ]]
    return out


def compute_compliance_kpis(compliance: pd.DataFrame) -> pd.DataFrame:
    if compliance.empty:
        return pd.DataFrame(columns=[
            "SupplierID","AuditSeverityAvg","CertsExpiring60d","ESGIncidents"
        ])

    today = pd.Timestamp.today().normalize()
    comp = compliance.copy()
    comp["DaysToExpiry"] = (comp["CertExpiryDate"] - today).dt.days

    grp = comp.groupby("SupplierID", as_index=False).agg(
        AuditSeverityAvg=("AuditSeverity", "mean"),
        ESGIncidents=("ESGIncidents", "sum"),
        CertRecords=("CertExpiryDate", "count"),
    )

    # count of certificates with expiry in next 60 days (including overdue)
    exp_counts = comp.assign(
        ExpiringSoon=(comp["DaysToExpiry"] <= 60).astype(int)
    ).groupby("SupplierID", as_index=False).agg(
        CertsExpiring60d=("ExpiringSoon", "sum")
    )

    out = grp.merge(exp_counts, on="SupplierID", how="left").fillna({"CertsExpiring60d": 0})
    return out


def compute_financial_kpis(financial: pd.DataFrame) -> pd.DataFrame:
    if financial.empty:
        return pd.DataFrame(columns=[
            "SupplierID","AvgPaymentDelayDays","DisputesPerInvoice"
        ])

    fin = financial.copy()
    fin["HasDispute"] = (fin["InvoiceDisputes"] > 0).astype(int)

    grp = fin.groupby("SupplierID", as_index=False).agg(
        AvgPaymentDelayDays=("PaymentDelayDays", "mean"),
        Invoices=("InvoiceDate", "count"),
        Disputes=("InvoiceDisputes", "sum"),
        DisputeInvoices=("HasDispute", "sum"),
    )

    # Use disputes-per-invoice for granularity
    grp["DisputesPerInvoice"] = safe_div(grp["Disputes"], grp["Invoices"]).fillna(0.0)

    out = grp[["SupplierID","AvgPaymentDelayDays","DisputesPerInvoice"]]
    return out


def build_supplier_dim(suppliers: pd.DataFrame, external: pd.DataFrame) -> pd.DataFrame:
    # One row per supplier + country external risk indices
    sup = suppliers.copy()
    out = sup.merge(external, on="Country", how="left")  # CountryRiskIndex, PortDelayIndex, FXVolatilityIndex
    return out


# ----------------------------
# Scoring
# ----------------------------
def score_and_classify(kpis: pd.DataFrame, dim: pd.DataFrame) -> pd.DataFrame:
    df = kpis.merge(dim, on="SupplierID", how="left", suffixes=("", "_dim"))

    # Normalize KPI columns to scores (0-100)
    # Delivery
    df["OTD_Score"]        = minmax_score(df["OTD_Pct"], invert=False)
    df["FillRate_Score"]   = minmax_score(df["FillRate_Pct"], invert=False)
    df["DelayDays_Score"]  = minmax_score(df["AvgDelayDays"], invert=True)

    # Quality (risk-y, so invert)
    df["DefectRate_Score"]     = minmax_score(df["DefectRate"], invert=True)
    df["AuditMajor_Score"]     = minmax_score(df["AuditFindingsMajor"], invert=True)
    df["CAPAOverdue_Score"]    = minmax_score(df["CAPAOverdueCount"], invert=True)

    # Compliance (risk-y, so invert)
    df["AuditSeverityAvg_Score"] = minmax_score(df["AuditSeverityAvg"], invert=True)
    df["CertsExpiring60d_Score"] = minmax_score(df["CertsExpiring60d"], invert=True)
    df["ESGIncidents_Score"]     = minmax_score(df["ESGIncidents"], invert=True)

    # Financial (risk-y, so invert)
    df["AvgPaymentDelay_Score"]   = minmax_score(df["AvgPaymentDelayDays"], invert=True)
    df["DisputesPerInvoice_Score"]= minmax_score(df["DisputesPerInvoice"], invert=True)

    # External (already "risk" indices; lower is better -> invert)
    df["CountryRiskIndex_Score"]  = minmax_score(df["CountryRiskIndex"], invert=True)
    df["PortDelayIndex_Score"]    = minmax_score(df["PortDelayIndex"], invert=True)
    df["FXVolatilityIndex_Score"] = minmax_score(df["FXVolatilityIndex"], invert=True)

    # Aggregate per dimension
    def weighted_sum(row, cols, weights):
        return sum(row[c] * w for c, w in weights.items())

    df["DeliveryScore"] = df.apply(lambda r: weighted_sum(r, DELIVERY_SUBWEIGHTS.keys(), DELIVERY_SUBWEIGHTS), axis=1)
    df["QualityScore"]  = df.apply(lambda r: weighted_sum(r, QUALITY_SUBWEIGHTS.keys(), QUALITY_SUBWEIGHTS), axis=1)
    df["ComplianceScore"]=df.apply(lambda r: weighted_sum(r, COMPLIANCE_SUBWEIGHTS.keys(), COMPLIANCE_SUBWEIGHTS), axis=1)
    df["FinancialScore"]= df.apply(lambda r: weighted_sum(r, FINANCIAL_SUBWEIGHTS.keys(), FINANCIAL_SUBWEIGHTS), axis=1)
    df["ExternalScore"] = df.apply(lambda r: weighted_sum(r, EXTERNAL_SUBWEIGHTS.keys(), EXTERNAL_SUBWEIGHTS), axis=1)

    # Final composite score (0–100, higher is better / lower risk)
    df["SupplierRiskScore"] = (
        DELIVERY_WEIGHT   * df["DeliveryScore"]   +
        QUALITY_WEIGHT    * df["QualityScore"]    +
        COMPLIANCE_WEIGHT * df["ComplianceScore"] +
        FINANCIAL_WEIGHT  * df["FinancialScore"]  +
        EXTERNAL_WEIGHT   * df["ExternalScore"]
    )

    # Risk band
    df["RiskLevel"] = df["SupplierRiskScore"].apply(risk_band)

    return df


# ----------------------------
# Main
# ----------------------------
def main():
    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", 200)

    print("📥 Loading inputs ...")
    suppliers, external, delivery, quality, compliance, financial = load_inputs()

    print("🧮 Computing KPIs ...")
    kpi_delivery   = compute_delivery_kpis(delivery)
    kpi_quality    = compute_quality_kpis(quality)
    kpi_compliance = compute_compliance_kpis(compliance)
    kpi_financial  = compute_financial_kpis(financial)

    # Merge KPI blocks
    kpis = (
        kpi_delivery
        .merge(kpi_quality,    on="SupplierID", how="left")
        .merge(kpi_compliance, on="SupplierID", how="left")
        .merge(kpi_financial,  on="SupplierID", how="left")
    )

    # Supplier dimension with external indices
    sup_dim = build_supplier_dim(suppliers, external)

    print("📊 Scoring & classifying ...")
    scored = score_and_classify(kpis, sup_dim)

    # Select & order columns for outputs
    kpi_cols = [
        "SupplierID","SupplierName","Country","Category","Criticality","AnnualSpend",
        "POCount","OTD_Pct","FillRate_Pct","AvgDelayDays",
        "DefectRate","AuditFindingsMajor","CAPAOverdueCount",
        "AuditSeverityAvg","CertsExpiring60d","ESGIncidents",
        "AvgPaymentDelayDays","DisputesPerInvoice",
        "CountryRiskIndex","PortDelayIndex","FXVolatilityIndex"
    ]
    kpis_export = scored[kpi_cols].sort_values(["Country","SupplierID"])

    score_cols = [
        "SupplierID","SupplierName","Country","Category","Criticality","AnnualSpend",
        # Dimension scores
        "DeliveryScore","QualityScore","ComplianceScore","FinancialScore","ExternalScore",
        # Final
        "SupplierRiskScore","RiskLevel"
    ]
    scores_export = scored[score_cols].sort_values("SupplierRiskScore", ascending=False)

    os.makedirs(DATA_DIR, exist_ok=True)
    kpis_export.to_csv(os.path.join(DATA_DIR, "supplier_kpis.csv"), index=False)
    scores_export.to_csv(os.path.join(DATA_DIR, "supplier_risk_score.csv"), index=False)

    # Console snapshot: Top 10 high-risk (lowest scores)
    worst = scores_export.nsmallest(10, "SupplierRiskScore")
    best  = scores_export.nlargest(10, "SupplierRiskScore")

    print("\n✅ Done. Files written:")
    print(f" - {os.path.join(DATA_DIR, 'supplier_kpis.csv')}")
    print(f" - {os.path.join(DATA_DIR, 'supplier_risk_score.csv')}")

    print("\n🔻 Top 10 High-Risk Suppliers (lowest scores):")
    print(worst[["SupplierID","SupplierName","Country","SupplierRiskScore","RiskLevel"]]
          .to_string(index=False, justify='left', col_space=12, formatters={"SupplierRiskScore":"{:.1f}".format}))

    print("\n🔺 Top 10 Low-Risk Suppliers (highest scores):")
    print(best[["SupplierID","SupplierName","Country","SupplierRiskScore","RiskLevel"]]
          .to_string(index=False, justify='left', col_space=12, formatters={"SupplierRiskScore":"{:.1f}".format}))





def get_scores_dataframe(data_dir="data"):
    # run the same logic as main(), but return the final scores_export DataFrame
    import os
    import pandas as pd
    # ... reuse your functions to compute 'scores_export'
    # return scores_export




if __name__ == "__main__":
    main()
