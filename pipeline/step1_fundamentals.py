"""Step 1: build a point-in-time annual fundamentals panel from SEC EDGAR.

Reads the SEC bulk XBRL file (companyfacts.zip) and, for every NYSE/Nasdaq
company, extracts one row per fiscal year with the 10-K line items the course
techniques need.  Each row carries the date the numbers were first FILED with
the SEC, so the backtest can only use information that was public on each
formation date (no look-ahead).

Outputs
  data/cache/fundamentals.parquet   one row per (cik, fiscal year end)
  data/cache/shares.parquet         every cover-page share count with its filing date
  data/cache/universe.parquet       cik, ticker, name, exchange
"""
import json
import zipfile
from collections import defaultdict

import numpy as np
import pandas as pd

from config import RAW, CACHE

ANNUAL_FORMS = {"10-K", "10-KT", "10-K405"}

# Line item -> ordered list of us-gaap tags to try ("dur" = flow over the year,
# "inst" = balance at year end).  The first tag with a value wins.
ITEMS = {
    # ---- income statement (flows)
    "revenue": ("dur", ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                        "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
                        "SalesRevenueGoodsNet", "SalesRevenueServicesNet", "RevenuesNetOfInterestExpense",
                        "RegulatedAndUnregulatedOperatingRevenue", "ElectricUtilityRevenue"]),
    "cogs": ("dur", ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold",
                     "CostOfServices", "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization",
                     "CostOfGoodsSoldExcludingDepreciationDepletionAndAmortization"]),
    "gross_profit": ("dur", ["GrossProfit"]),
    "sga": ("dur", ["SellingGeneralAndAdministrativeExpense", "GeneralAndAdministrativeExpense"]),
    "rnd": ("dur", ["ResearchAndDevelopmentExpense",
                    "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"]),
    "dep_amort": ("dur", ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization",
                          "DepreciationAmortizationAndAccretionNet", "Depreciation",
                          "DepreciationNonproduction"]),
    "ebit": ("dur", ["OperatingIncomeLoss"]),
    "pretax": ("dur", ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
                       "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
                       "IncomeLossFromContinuingOperationsBeforeIncomeTaxesDomestic"]),
    "interest_exp": ("dur", ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt",
                             "InterestAndDebtExpense", "InterestPaidNet"]),
    "tax": ("dur", ["IncomeTaxExpenseBenefit"]),
    "net_income": ("dur", ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"]),
    "diluted_shares": ("dur", ["WeightedAverageNumberOfDilutedSharesOutstanding",
                               "WeightedAverageNumberOfShareOutstandingBasicAndDiluted",
                               "WeightedAverageNumberOfSharesOutstandingBasic"]),
    # ---- cash flow statement (flows)
    "cfo": ("dur", ["NetCashProvidedByUsedInOperatingActivities",
                    "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"]),
    "capex": ("dur", ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets",
                      "PaymentsForCapitalImprovements", "PaymentsToAcquireOtherPropertyPlantAndEquipment"]),
    "dividends": ("dur", ["PaymentsOfDividends", "PaymentsOfDividendsCommonStock", "PaymentsOfOrdinaryDividends"]),
    "buybacks": ("dur", ["PaymentsForRepurchaseOfCommonStock", "PaymentsForRepurchaseOfEquity"]),
    "issuance": ("dur", ["ProceedsFromIssuanceOfCommonStock", "ProceedsFromIssuanceOrSaleOfEquity",
                         "ProceedsFromStockOptionsExercised"]),
    # ---- balance sheet (instants)
    "total_assets": ("inst", ["Assets"]),
    "current_assets": ("inst", ["AssetsCurrent"]),
    "current_liabilities": ("inst", ["LiabilitiesCurrent"]),
    "total_liabilities": ("inst", ["Liabilities"]),
    "cash": ("inst", ["CashAndCashEquivalentsAtCarryingValue",
                      "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents", "Cash",
                      "CashAndDueFromBanks"]),
    "st_investments": ("inst", ["ShortTermInvestments", "MarketableSecuritiesCurrent",
                                "AvailableForSaleSecuritiesDebtSecuritiesCurrent", "AvailableForSaleSecuritiesCurrent"]),
    "receivables": ("inst", ["AccountsReceivableNetCurrent", "ReceivablesNetCurrent",
                             "AccountsNotesAndLoansReceivableNetCurrent"]),
    "inventory": ("inst", ["InventoryNet", "InventoryFinishedGoodsNetOfReserves"]),
    "ppe": ("inst", ["PropertyPlantAndEquipmentNet",
                     "PropertyPlantAndEquipmentAndFinanceLeaseRightOfUseAssetAfterAccumulatedDepreciationAndAmortization"]),
    "lt_debt": ("inst", ["LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations",
                         "LongTermDebt", "LongTermNotesPayable", "SeniorLongTermNotes",
                         "LongTermDebtAndFinanceLeaseObligationsNoncurrent" ]),
    "st_debt": ("inst", ["DebtCurrent", "LongTermDebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent",
                         "ShortTermBorrowings", "CommercialPaper"]),
    "lease_liab": ("inst", ["OperatingLeaseLiabilityNoncurrent", "OperatingLeaseLiability"]),
    "equity": ("inst", ["StockholdersEquity",
                        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"]),
    "minority": ("inst", ["MinorityInterest"]),
    "preferred": ("inst", ["PreferredStockValue", "PreferredStockValueOutstanding"]),
    "retained_earnings": ("inst", ["RetainedEarningsAccumulatedDeficit"]),
}

SHARE_TAGS = [("dei", "EntityCommonStockSharesOutstanding")]


def load_universe():
    d = json.load(open(RAW / "company_tickers_exchange.json"))
    df = pd.DataFrame(d["data"], columns=d["fields"])
    df = df[df["exchange"].isin(["NYSE", "Nasdaq"])]
    df = df[~df["ticker"].str.contains(r"[\^]", regex=True, na=True)]
    # One listing per company: the first ticker SEC lists is the primary class.
    df = df.drop_duplicates("cik", keep="first")
    df["ticker"] = df["ticker"].str.replace(".", "-", regex=False)
    return df.reset_index(drop=True)


def _days(a, b):
    return (pd.Timestamp(b) - pd.Timestamp(a)).days


def parse_company(facts):
    gaap = facts.get("facts", {}).get("us-gaap", {})
    dei = facts.get("facts", {}).get("dei", {})
    if not gaap:
        return None, None

    # values[(item, end)] = (filed, value, tag_rank)
    values = {}
    fye_filed = {}   # fiscal-year-end -> first filing date of a 10-K whose current year ends there
    accn_max_end = defaultdict(str)
    accn_filed = {}

    for item, (kind, tags) in ITEMS.items():
        for rank, tag in enumerate(tags):
            node = gaap.get(tag)
            if not node:
                continue
            units = node.get("units", {})
            entries = units.get("USD") or units.get("shares") or units.get("USD/shares") or []
            for e in entries:
                if e.get("form") not in ANNUAL_FORMS:
                    continue
                end = e.get("end")
                if kind == "dur":
                    st = e.get("start")
                    if not st:
                        continue
                    dur = _days(st, end)
                    if dur < 340 or dur > 390:
                        continue
                    if item in ("revenue", "net_income", "cfo", "ebit"):
                        if end > accn_max_end[e["accn"]]:
                            accn_max_end[e["accn"]] = end
                        accn_filed[e["accn"]] = e["filed"]
                key = (item, end)
                cand = (e["filed"], rank, e["val"])
                old = values.get(key)
                # prefer the earliest filing (as originally reported, not restated), then the better tag
                if old is None or (cand[0], rank) < (old[0], old[1]):
                    values[key] = cand

    for accn, end in accn_max_end.items():
        f = accn_filed[accn]
        if end not in fye_filed or f < fye_filed[end]:
            fye_filed[end] = f
    if not fye_filed:
        return None, None

    # every year-end that appears as an annual period (including comparatives)
    ends = sorted({end for (item, end) in values if ITEMS[item][0] == "dur"})
    rows = []
    for end in ends:
        row = {"fye": end}
        filed_dates = []
        for item, (kind, _) in ITEMS.items():
            v = values.get((item, end))
            if v is None and kind == "inst":
                # tolerate a few days' mismatch between period end and balance-sheet date
                for k in range(1, 8):
                    for sgn in (-1, 1):
                        alt = (pd.Timestamp(end) + pd.Timedelta(days=sgn * k)).strftime("%Y-%m-%d")
                        v = values.get((item, alt))
                        if v is not None:
                            break
                    if v is not None:
                        break
            if v is not None:
                row[item] = v[2]
                if item in ("revenue", "net_income", "total_assets"):
                    filed_dates.append(v[0])
        # availability: the first 10-K that reported this year as its current year;
        # otherwise the first filing that contained the comparative numbers.
        row["filed"] = fye_filed.get(end) or (min(filed_dates) if filed_dates else None)
        row["is_fye"] = end in fye_filed
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty or "total_assets" not in df:
        return None, None
    df["fye"] = pd.to_datetime(df["fye"])
    df["filed"] = pd.to_datetime(df["filed"])
    # Drop odd annual periods that overlap a true fiscal year (e.g. transition periods)
    df = df.sort_values(["is_fye", "fye"], ascending=[False, True])
    keep = []
    for _, r in df.iterrows():
        if all(abs((r["fye"] - k).days) > 300 for k in keep):
            keep.append(r["fye"])
    df = df[df["fye"].isin(keep)].sort_values("fye").reset_index(drop=True)

    # ---- cover-page share counts (any form), used for point-in-time market caps
    sh_rows = []
    for tax, tag in SHARE_TAGS:
        node = dei.get(tag)
        if not node:
            continue
        per = defaultdict(set)
        meta = {}
        for e in node.get("units", {}).get("shares", []):
            per[(e["accn"], e["end"])].add(e["val"])
            meta[(e["accn"], e["end"])] = e["filed"]
        for (accn, end), vals in per.items():
            sh_rows.append({"end": end, "filed": meta[(accn, end)], "shares": float(sum(vals))})
    sh = pd.DataFrame(sh_rows)
    return df, sh


def main():
    uni = load_universe()
    print("listed companies:", len(uni))
    ciks = set(uni["cik"])
    frames, shares = [], []
    zf = zipfile.ZipFile(RAW / "companyfacts.zip")
    names = {int(n[3:13]): n for n in zf.namelist() if n.startswith("CIK")}
    for i, cik in enumerate(sorted(ciks)):
        n = names.get(cik)
        if not n:
            continue
        try:
            facts = json.loads(zf.read(n))
            df, sh = parse_company(facts)
        except Exception as ex:  # malformed filer data: skip the firm
            print("skip", cik, ex)
            continue
        if df is not None and len(df):
            df.insert(0, "cik", cik)
            frames.append(df)
            if sh is not None and len(sh):
                sh.insert(0, "cik", cik)
                shares.append(sh)
        if i % 500 == 0:
            print(i, "/", len(ciks))
    fund = pd.concat(frames, ignore_index=True)
    fund = fund[fund["fye"] >= "2008-01-01"]
    num = [c for c in fund.columns if c not in ("cik", "fye", "filed", "is_fye")]
    fund[num] = fund[num].astype("float64")
    fund.to_parquet(CACHE / "fundamentals.parquet", index=False)
    sh = pd.concat(shares, ignore_index=True)
    sh["end"] = pd.to_datetime(sh["end"], errors="coerce")
    sh["filed"] = pd.to_datetime(sh["filed"], errors="coerce")
    sh.to_parquet(CACHE / "shares.parquet", index=False)
    uni[uni["cik"].isin(fund["cik"].unique())].to_parquet(CACHE / "universe.parquet", index=False)
    print("firms:", fund["cik"].nunique(), "firm-years:", len(fund))


if __name__ == "__main__":
    main()
