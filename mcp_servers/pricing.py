from mcp.server.fastmcp import FastMCP
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import yaml
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)



with open("config.yaml", "r") as file:
        config = yaml.safe_load(file)

_filepath=config["data"]["path"]
mcp = FastMCP("PricingServer")

def load_data():
    try:
        if _filepath.lower().endswith('.csv'):
            df = pd.read_csv(_filepath)
        else:
            df = pd.read_excel(_filepath)
            
        if not df.empty:
            print(f'Loaded dataframe with {len(df)} rows')
            return df  # Added return statement so you can use the data
        else:
            raise ValueError(f'Empty dataframe found at {_filepath}')
            
    except Exception as e:
        raise ValueError(f'Error: {str(e)}')


def create_rnn_sequences(scaled_values: np.ndarray, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    if len(scaled_values) <= lookback:
        return np.empty((0, lookback, scaled_values.shape[1])), np.empty((0,))

    X = np.array([
        scaled_values[index:index + lookback]
        for index in range(len(scaled_values) - lookback)
    ])
    y = np.array([
        scaled_values[index + lookback, -1]
        for index in range(len(scaled_values) - lookback)
    ])
    return X, y


def build_lstm_model(keras, lookback: int, feature_count: int, settings: dict):
    model = keras.Sequential([
        keras.layers.Input(shape=(lookback, feature_count)),
        keras.layers.LSTM(
            int(settings.get("units", 32)),
            recurrent_dropout=float(settings.get("recurrent_dropout", 0.0))
        ),
        keras.layers.Dense(1)
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=float(settings.get("learning_rate", 0.001))
        ),
        loss="mse"
    )
    return model


def calculate_forecast_metrics(
    actual: np.ndarray,
    predicted: np.ndarray
) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))

    nonzero = actual != 0
    mape = (
        float(np.mean(
            np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])
        ) * 100)
        if nonzero.any()
        else None
    )

    actual_sum = np.sum(np.abs(actual))
    wape = (
        float(np.sum(np.abs(actual - predicted)) / actual_sum * 100)
        if actual_sum != 0
        else None
    )

    return {
        "rmse": round(rmse, 2),
        "mape_pct": round(mape, 2) if mape is not None else None,
        "wape_pct": round(wape, 2) if wape is not None else None
    }
           
@mcp.tool()
def calculate_price_elasticity(
    upc: int
) -> dict:
    """
    Calculate Price Elasticity of Demand (PED) for a UPC using
    multivariate log-log linear regression.

    Model:
        log(UNITS) =
            beta_0
            + beta_1 * log(PRICE)
            + beta_2 * FEATURE
            + beta_3 * DISPLAY
            + beta_4 * TPR_ONLY

    Args:
        csv_path: Path to the retail CSV dataset.
        upc: UPC/product identifier.

    Returns:
        Dictionary containing PED, R-squared, promotion effects,
        sample size, and average price.
    """

    # ---------------------------------------------------------
    # Load data
    # ---------------------------------------------------------
    try:
        df = load_data()
    except Exception as e:
        return {
            "error": f"Unable to read CSV file: {str(e)}"
        }

    # ---------------------------------------------------------
    # Validate required columns
    # ---------------------------------------------------------
    required_columns = [
        "UPC",
        "UNITS",
        "PRICE"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        return {
            "error": f"Missing required columns: {missing_columns}"
        }

    # ---------------------------------------------------------
    # Filter UPC
    # ---------------------------------------------------------
    product_data = df[df["UPC"] == upc].copy()

    if product_data.empty:
        return {
            "error": f"No observations found for UPC {upc}"
        }

    # ---------------------------------------------------------
    # Clean data
    # ---------------------------------------------------------
    product_data["UNITS"] = pd.to_numeric(
        product_data["UNITS"],
        errors="coerce"
    )

    product_data["PRICE"] = pd.to_numeric(
        product_data["PRICE"],
        errors="coerce"
    )

    product_data = product_data.dropna(
        subset=["UNITS", "PRICE"]
    )

    # Log transformation requires positive values
    product_data = product_data[
        (product_data["UNITS"] > 0) &
        (product_data["PRICE"] > 0)
    ]

    if len(product_data) < 5:
        return {
            "error": (
                "Insufficient valid observations. "
                "At least 5 positive price/unit observations are required."
            )
        }

    # ---------------------------------------------------------
    # Log transformation
    # ---------------------------------------------------------
    product_data["log_units"] = np.log(
        product_data["UNITS"]
    )

    product_data["log_price"] = np.log(
        product_data["PRICE"]
    )

    # ---------------------------------------------------------
    # Feature selection
    # ---------------------------------------------------------
    feature_cols = ["log_price"]

    for col in ["FEATURE", "DISPLAY", "TPR_ONLY"]:

        if col in product_data.columns:

            product_data[col] = pd.to_numeric(
                product_data[col],
                errors="coerce"
            ).fillna(0)

            # Only include variables with variation
            if product_data[col].nunique() > 1:
                feature_cols.append(col)

    # ---------------------------------------------------------
    # Prepare X and y
    # ---------------------------------------------------------
    X = product_data[feature_cols]
    y = product_data["log_units"]

    # ---------------------------------------------------------
    # Fit regression
    # ---------------------------------------------------------
    model = LinearRegression()

    try:
        model.fit(X, y)
    except Exception as e:
        return {
            "error": f"Regression failed: {str(e)}"
        }

    # ---------------------------------------------------------
    # Price elasticity
    # ---------------------------------------------------------
    price_coeff_index = feature_cols.index("log_price")

    ped_elasticity = model.coef_[price_coeff_index]

    r_squared = model.score(X, y)

    # ---------------------------------------------------------
    # Promotion effects
    # ---------------------------------------------------------
    promo_effects = {}

    for idx, col in enumerate(feature_cols):

        if col == "log_price":
            continue

        coefficient = model.coef_[idx]

        uplift = (
            np.exp(coefficient) - 1
        ) * 100

        promo_effects[col] = round(
            float(uplift),
            2
        )

    # ---------------------------------------------------------
    # Product name
    # ---------------------------------------------------------
    if "DESCRIPTION" in product_data.columns:
        product_name = str(
            product_data["DESCRIPTION"].iloc[0]
        )
    else:
        product_name = f"UPC {upc}"

    # ---------------------------------------------------------
    # Result
    # ---------------------------------------------------------
    return {
        "upc": int(upc),

        "product_name": product_name,

        "multivariate_ped_elasticity": round(
            float(ped_elasticity),
            3
        ),

        "interpretation": (
            "Elastic"
            if abs(ped_elasticity) > 1
            else "Inelastic"
        ),

        "r_squared": round(
            float(r_squared),
            3
        ),

        "sample_size": int(
            len(product_data)
        ),

        "controlling_variables": feature_cols[1:],

        "promotion_uplifts": promo_effects,

        "avg_unit_price": round(
            float(product_data["PRICE"].mean()),
            2
        )
    }

@mcp.tool()
def calculate_market_share(upc: int) -> dict:
    """
    Calculate dollar and unit market share for a UPC within its category.

    Dollar share is the UPC's total SPEND divided by total SPEND for all UPCs
    in the UPC's category. Unit share is the UPC's total UNITS divided by total
    UNITS in the same category. Both measures use all available observations
    in the dataset.

    Internal competitors are other UPCs with the same manufacturer as the
    target UPC. External competitors are UPCs from different manufacturers.
    Each competitor is reported with category-level dollar and unit share.

    Args:
        upc: UPC/product identifier.

    Returns:
        Dictionary containing category and subcategory context, UPC totals,
        category totals, dollar/unit market shares, ranks, and observation
        counts. Returns an error dictionary if the UPC or required data is not
        available.
    """
    try:
        df = load_data()
    except Exception as exc:
        return {"status": "error", "error": f"Unable to read data file: {exc}"}

    required_columns = {
        "UPC",
        "UNITS",
        "SPEND",
        "CATEGORY",
        "SUB_CATEGORY",
    }
    missing_columns = sorted(required_columns.difference(df.columns))
    if missing_columns:
        return {
            "status": "error",
            "error": f"Missing required columns: {missing_columns}",
        }

    df = df.copy()
    df["UPC"] = pd.to_numeric(df["UPC"], errors="coerce")
    df["UNITS"] = pd.to_numeric(df["UNITS"], errors="coerce")
    df["SPEND"] = pd.to_numeric(df["SPEND"], errors="coerce")
    df = df.dropna(subset=["UPC", "UNITS", "SPEND", "CATEGORY"])

    product_data = df[df["UPC"] == upc].copy()

    if product_data["STORE_ID"].nunique()>1:
        product_data=product_data.groupby("WEEK_END_DATE",as_index=False).agg({"UNITS":"sum","SPEND":"sum","CATEGORY":"first","SUB_CATEGORY":"first","DESCRIPTION":"first","MANUFACTURER":"first"})

    if product_data.empty:
        return {
            "status": "error",
            "error": f"No observations found for UPC {upc}",
        }

    product_data = product_data.copy()
    product_data["WEEK_END_DATE"] = pd.to_datetime(
        product_data["WEEK_END_DATE"],
        errors="coerce"
    )
    product_data = product_data.dropna(subset=["WEEK_END_DATE"]).sort_values(
        "WEEK_END_DATE"
    )
    if product_data.empty:
        return {
            "status": "error",
            "error": f"No valid dates found for UPC {upc}",
        }

    category = str(product_data["CATEGORY"].iloc[0]).strip()
    subcategory = (
        str(product_data["SUB_CATEGORY"].iloc[0]).strip()
        if "SUB_CATEGORY" in product_data.columns
        else None
    )

    category_data = df[
        df["CATEGORY"].astype(str).str.strip().str.upper()
        == category.upper()
    ].copy()
    if category_data.empty:
        return {
            "status": "error",
            "error": f"No category denominator found for UPC {upc}",
        }

    category_unit_total = float(category_data["UNITS"].sum())
    category_dollar_total = float(category_data["SPEND"].sum())
    upc_unit_total = float(product_data["UNITS"].sum())
    upc_dollar_total = float(product_data["SPEND"].sum())

    if upc_unit_total < 0 or upc_dollar_total < 0:
        return {
            "status": "error",
            "error": "Market share cannot be calculated from negative sales values.",
        }

    unit_share_pct = (
        upc_unit_total / category_unit_total * 100
        if category_unit_total != 0
        else None
    )
    dollar_share_pct = (
        upc_dollar_total / category_dollar_total * 100
        if category_dollar_total != 0
        else None
    )

    upc_yoy_growth_pct = None
    upc_dollar_yoy_growth_pct = None
    yoy_period = None

    product_data["_YEAR"] = product_data["WEEK_END_DATE"].dt.year
    complete_year_counts = (
        product_data.groupby("_YEAR")
        .size()
        .to_dict()
    )
    complete_years = [
        year
        for year, week_count in complete_year_counts.items()
        if week_count >= 48
    ]
    if len(complete_years) >= 2:
        complete_years.sort()
        current_year = complete_years[-1]
        prior_year = current_year - 1

        if prior_year in complete_year_counts:
            current_year_data = product_data[
                product_data["_YEAR"] == current_year
            ]
            prior_year_data = product_data[
                product_data["_YEAR"] == prior_year
            ]

            upc_current_units = float(current_year_data["UNITS"].sum())
            upc_prior_units = float(prior_year_data["UNITS"].sum())
            upc_current_spend = float(current_year_data["SPEND"].sum())
            upc_prior_spend = float(prior_year_data["SPEND"].sum())

            if upc_prior_units != 0:
                upc_yoy_growth_pct = round(
                    (upc_current_units - upc_prior_units)
                    / upc_prior_units * 100,
                    2
                )
            if upc_prior_spend != 0:
                upc_dollar_yoy_growth_pct = round(
                    (upc_current_spend - upc_prior_spend)
                    / upc_prior_spend * 100,
                    2
                )

            yoy_period = f"{prior_year} vs {current_year}"


    category_rankings = (
        category_data.groupby("UPC", as_index=False)[["UNITS", "SPEND"]]
        .sum()
    )
    category_rankings["DOLLAR_RANK"] = (
        category_rankings["SPEND"].rank(method="dense", ascending=False).astype(int)
    )
    category_rankings["UNIT_RANK"] = (
        category_rankings["UNITS"].rank(method="dense", ascending=False).astype(int)
    )
    target_rankings = category_rankings[
        category_rankings["UPC"] == upc
    ]

    dollar_rank = (
        int(target_rankings["DOLLAR_RANK"].iloc[0])
        if not target_rankings.empty
        else None
    )
    unit_rank = (
        int(target_rankings["UNIT_RANK"].iloc[0])
        if not target_rankings.empty
        else None
    )

    description = (
        str(product_data["DESCRIPTION"].iloc[0])
        if "DESCRIPTION" in product_data.columns
        and pd.notna(product_data["DESCRIPTION"].iloc[0])
        else f"UPC {upc}"
    )
    manufacturer = (
        str(product_data["MANUFACTURER"].iloc[0])
        if "MANUFACTURER" in product_data.columns
        and pd.notna(product_data["MANUFACTURER"].iloc[0])
        else None
    )

    date_columns = {}
    if "WEEK_END_DATE" in df.columns:
        dates = pd.to_datetime(product_data["WEEK_END_DATE"], errors="coerce").dropna()
        if not dates.empty:
            date_columns = {
                "analysis_start_date": dates.min().strftime("%Y-%m-%d"),
                "analysis_end_date": dates.max().strftime("%Y-%m-%d"),
            }

    subcategory_share = None
    if subcategory:
        subcategory_data = df[
            df["SUB_CATEGORY"].astype(str).str.strip().str.upper()
            == subcategory.upper()
        ]
        subcategory_unit_total = float(subcategory_data["UNITS"].sum())
        subcategory_dollar_total = float(subcategory_data["SPEND"].sum())
        subcategory_share = {
            "unit_share_pct": round(
                upc_unit_total / subcategory_unit_total * 100,
                2
            ) if subcategory_unit_total != 0 else None,
            "dollar_share_pct": round(
                upc_dollar_total / subcategory_dollar_total * 100,
                2
            ) if subcategory_dollar_total != 0 else None,
        }

    competitor_columns = ["UPC", "UNITS", "SPEND"]
    for optional_column in ("DESCRIPTION", "MANUFACTURER"):
        if optional_column in category_data.columns:
            competitor_columns.append(optional_column)

    competitor_agg = (
        category_data
        .groupby("UPC", as_index=False)[["UNITS", "SPEND"]]
        .sum()
    )
    metadata = (
        category_data
        .drop_duplicates("UPC")
        .set_index("UPC")
    )

    competitor_agg["dollar_share_pct"] = (
        competitor_agg["SPEND"].div(category_dollar_total).mul(100)
        if category_dollar_total != 0
        else np.nan
    ).round(2)
    competitor_agg["unit_share_pct"] = (
        competitor_agg["UNITS"].div(category_unit_total).mul(100)
        if category_unit_total != 0
        else np.nan
    ).round(2)
    competitor_agg["dollar_rank"] = (
        competitor_agg["SPEND"].rank(method="dense", ascending=False).astype(int)
    )
    competitor_agg["unit_rank"] = (
        competitor_agg["UNITS"].rank(method="dense", ascending=False).astype(int)
    )

    def build_competitor_list(row_mask):
        competitor_rows = competitor_agg[
            row_mask & (competitor_agg["UPC"] != upc)
        ].copy()
        competitor_rows = competitor_rows.sort_values(
            ["UNITS", "SPEND"],
            ascending=False
        )

        competitors = []
        for competitor in competitor_rows.itertuples(index=False):
            competitor_upc = int(competitor.UPC)
            competitor_meta = metadata.loc[competitor_upc]
            competitor_description = (
                str(competitor_meta["DESCRIPTION"])
                if "DESCRIPTION" in competitor_meta
                and pd.notna(competitor_meta["DESCRIPTION"])
                else f"UPC {competitor_upc}"
            )
            competitor_manufacturer = (
                str(competitor_meta["MANUFACTURER"])
                if "MANUFACTURER" in competitor_meta
                and pd.notna(competitor_meta["MANUFACTURER"])
                else None
            )
            competitors.append({
                "upc": competitor_upc,
                "description": competitor_description,
                "manufacturer": competitor_manufacturer,
                "unit_share_pct": (
                    None
                    if pd.isna(competitor.unit_share_pct)
                    else float(competitor.unit_share_pct)
                ),
                "dollar_share_pct": (
                    None
                    if pd.isna(competitor.dollar_share_pct)
                    else float(competitor.dollar_share_pct)
                ),
                "unit_rank": int(competitor.unit_rank),
                "dollar_rank": int(competitor.dollar_rank),
                "units": round(float(competitor.UNITS), 2),
                "spend": round(float(competitor.SPEND), 2),
            })
        return competitors

    competitor_manufacturers = (
        metadata["MANUFACTURER"].astype(str).str.strip()
        if "MANUFACTURER" in metadata.columns
        else pd.Series(dtype=str)
    )
    internal_upcs = (
        competitor_manufacturers[
            competitor_manufacturers.str.upper()
            == str(manufacturer).strip().upper()
        ].index
        if manufacturer is not None
        else []
    )
    internal_mask = competitor_agg["UPC"].isin(internal_upcs)
    external_mask = ~internal_mask

    internal_competitors = build_competitor_list(internal_mask)
    external_competitors = build_competitor_list(external_mask)

    internal_units = sum(
        float(row["units"]) for row in internal_competitors
    )
    internal_spend = sum(
        float(row["spend"]) for row in internal_competitors
    )
    external_units = sum(
        float(row["units"]) for row in external_competitors
    )
    external_spend = sum(
        float(row["spend"]) for row in external_competitors
    )

    return {
        "status": "success",
        "upc": int(upc),
        "description": description,
        "manufacturer": manufacturer,
        "category": category,
        "subcategory": subcategory,
        "scope": "entire available period",
        "UPC YoY Growth": upc_yoy_growth_pct,
        "unit_sales_yoy_growth_pct": upc_yoy_growth_pct,
        "dollar_sales_yoy_growth_pct": upc_dollar_yoy_growth_pct,
        "yoy_comparison": yoy_period,
        "market_share": {
            "dollar_share_pct": (
                round(dollar_share_pct, 2)
                if dollar_share_pct is not None
                else None
            ),
            "unit_share_pct": (
                round(unit_share_pct, 2)
                if unit_share_pct is not None
                else None
            ),
            "category_dollar_rank": dollar_rank,
            "category_unit_rank": unit_rank,
        },
        "subcategory_market_share": subcategory_share,
        "competitors": {
            "internal": {
                "definition": "Other UPCs with the same manufacturer",
                "manufacturer": manufacturer,
                "count": len(internal_competitors),
                "aggregate_unit_share_pct": round(
                    (internal_units + upc_unit_total)
                    / category_unit_total * 100,
                    2
                ) if category_unit_total != 0 else None,
                "aggregate_dollar_share_pct": round(
                    (internal_spend + upc_dollar_total)
                    / category_dollar_total * 100,
                    2
                ) if category_dollar_total != 0 else None,
                "list": internal_competitors,
            },
            "external": {
                "definition": "UPCs with different manufacturers",
                "count": len(external_competitors),
                "aggregate_unit_share_pct": round(
                    external_units / category_unit_total * 100,
                    2
                ) if category_unit_total != 0 else None,
                "aggregate_dollar_share_pct": round(
                    external_spend / category_dollar_total * 100,
                    2
                ) if category_dollar_total != 0 else None,
                "list": external_competitors,
            },
        },
        "totals": {
            "upc_units": round(upc_unit_total, 2),
            "upc_spend": round(upc_dollar_total, 2),
            "category_units": round(category_unit_total, 2),
            "category_spend": round(category_dollar_total, 2),
        },
        "observation_count": int(len(product_data)),
        "unique_category_upcs": int(category_rankings["UPC"].nunique()),
        **date_columns,
    }

@mcp.tool()
def _forecast_demand(f_level: str, 
                     category: str,
                     N: int | None = None) -> dict:
    """
    Forecast demand for N horizons ahead for a given hierarchy level.

    Current implementation:
    - Aggregates data at the requested hierarchy level.
    - Uses the last `horizon` observations as a holdout test set.
    - Trains an LSTM recurrent neural network on historical observations.
    - Predicts the holdout horizon recursively.
    """

    try:
        # ---------------------------------------------------------
        # 1. Load data
        # ---------------------------------------------------------
        df = load_data()

        if df.empty:
            return {"error": "Dataset is empty."}
        else:
            print(f'Loaded dataset with {len(df)} rows')

    except Exception as e:
        return {
            "error": f"Unable to read data file: {str(e)}"
        }

    try:
        # ---------------------------------------------------------
        # 2. Validate forecasting level
        # ---------------------------------------------------------
        f_level = f_level.lower().strip()

        if f_level != "category":
            return {
                "error": (
                    f"Unsupported forecasting level: '{f_level}'. "
                    "Currently supported level: 'category'."
                )
            }

        if N is not None and N <= 0:
           print(f'Warning: Invalid horizon {N}, using default from config')
           horizon = int(config["forecast"]["horizon"])
        elif N is not None:
             horizon=int(N)
        else:
            horizon = int(config["forecast"]["horizon"])
        
        # ---------------------------------------------------------
        # 3. Filter hierarchy level
        # ---------------------------------------------------------
        
        #category = config["forecast"]["name"]
        category = category.strip()

        if "CATEGORY" not in df.columns:
            return {
                "error": "CATEGORY column not found in dataset."
            }

        df = df[df["CATEGORY"].astype(str).str.strip().str.upper()== category.upper()].copy()
        
        if df.empty:
            return {
                "error": f"No data found for category: {category}"
            }

        # ---------------------------------------------------------
        # 4. Create time variable
        # ---------------------------------------------------------
        if "WEEK_END_DATE" not in df.columns:
            return {
                "error": "WEEK_END_DATE column not found in dataset."
            }

        df["time"] = pd.to_datetime(
            df["WEEK_END_DATE"],
            errors="coerce"
        )

        # Remove invalid dates
        df = df.dropna(subset=["time"])

        if df.empty:
            return {
                "error": "No valid dates found in WEEK_END_DATE."
            }

        # ---------------------------------------------------------
        # 5. Aggregate to category-week level
        # ---------------------------------------------------------
        agg_dict = {
            # Target variable
            "UNITS": "sum",

            # Price features
            "BASE_PRICE": "mean",
            "PRICE": "mean",

            # Promotional indicators
            "FEATURE": "max",
            "DISPLAY": "max",
            "TPR_ONLY": "max",
        }

        missing_agg_cols = [
            col for col in agg_dict
            if col not in df.columns
        ]

        if missing_agg_cols:
            return {
                "error": (
                    "Missing columns required for aggregation: "
                    f"{missing_agg_cols}"
                )
            }

        df = (
            df.groupby("time", as_index=False)
              .agg(agg_dict)
              .sort_values("time")
              .reset_index(drop=True)
        )

        # ---------------------------------------------------------
        # 6. Validate required columns
        # ---------------------------------------------------------
        missing_cols = [
            col
            for col in config["forecast"]["required_data"]
            if col not in df.columns
        ]

        if missing_cols:
            return {
                "error": (
                    "Missing required columns in dataset: "
                    f"{missing_cols}"
                )
            }

        # ---------------------------------------------------------
        # 7. Handle missing values
        # ---------------------------------------------------------
        strategies = config["forecast"][
            "data_preprocessing"
        ]["missing_value_strategy"]

        for k, v in strategies.items():

            if k not in df.columns:
                continue

            if v == "forward_fill":
                df[k] = df[k].ffill().bfill()

            else:
                df[k] = df[k].fillna(v)

        # ---------------------------------------------------------
        # 8. Feature Engineering
        # ---------------------------------------------------------


        df["discount_depth"] = np.where(
            df["BASE_PRICE"] > 0,
            (df["BASE_PRICE"] - df["PRICE"])
            / df["BASE_PRICE"],
            0
        )

        # Promotional indicator
        df["is_promo"] = (
            (df["FEATURE"] == 1)
            | (df["TPR_ONLY"] == 1)
            | (df["DISPLAY"] == 1)
        ).astype(int)

        # Replace infinite values
        df.replace(
            [np.inf, -np.inf],
            np.nan,
            inplace=True
        )

        # Final missing-value handling after feature engineering
        df = df.dropna(
            subset=[
                "UNITS",
                "BASE_PRICE",
                "PRICE",
                "FEATURE",
                "DISPLAY",
                "TPR_ONLY",
                "discount_depth",
                "is_promo"
            ]
        )

        # ---------------------------------------------------------
        # 9. Define features and horizon
        # ---------------------------------------------------------
        features = [
            "BASE_PRICE",
            "PRICE",
            "FEATURE",
            "DISPLAY",
            "TPR_ONLY",
            "discount_depth",
            "is_promo"
        ]

       

        target_variable = config["forecast"][
            "target_variable"
        ]

        # ---------------------------------------------------------
        # 10. Validate dataset size
        # ---------------------------------------------------------
        if len(df) <= horizon:
            return {
                "error": (
                    f"Insufficient observations. "
                    f"Need more than {horizon} rows, "
                    f"but only {len(df)} are available."
                )
            }

        # ---------------------------------------------------------
        # 11. Prepare recurrent neural network inputs
        # ---------------------------------------------------------
        try:
            import tensorflow as tf
            from tensorflow import keras
        except ImportError:
            return {
                "status": "error",
                "error": (
                    "TensorFlow is not installed. Install the "
                    "tensorflow dependency to use the RNN forecast."
                )
            }

        train_df = df.iloc[:-horizon].copy()
        test_df = df.iloc[-horizon:].copy()

        if len(train_df) < 12:
            return {
                "error": (
                    "Insufficient observations for RNN training. "
                    "At least 12 pre-holdout observations are required."
                )
            }

        rnn_settings = config["forecast"].get("rnn", {})
        lookback = int(rnn_settings.get("lookback", 8))
        lookback = min(lookback, max(2, len(train_df) // 2))

        sequence_columns = features + [target_variable]
        scaler = MinMaxScaler()
        scaler.fit(train_df[sequence_columns])

        train_scaled = scaler.transform(train_df[sequence_columns])

        X_train, y_train = create_rnn_sequences(train_scaled, lookback)

        if len(X_train) == 0:
            return {
                "error": "Insufficient observations to create RNN sequences."
            }

        # ---------------------------------------------------------
        # 12. Train LSTM model
        # ---------------------------------------------------------
        tf.random.set_seed(42)
        keras.utils.set_random_seed(42)

        model = build_lstm_model(
            keras,
            lookback,
            len(sequence_columns),
            rnn_settings
        )

        model.fit(
            X_train,
            y_train,
            epochs=int(rnn_settings.get("epochs", 100)),
            batch_size=int(rnn_settings.get("batch_size", 16)),
            verbose=0,
            shuffle=False
        )

        # ---------------------------------------------------------
        # 13. Predict holdout horizon recursively
        # ---------------------------------------------------------
        window = train_scaled[-lookback:].copy()
        predictions_scaled = []
        target_min = float(train_df[target_variable].min())
        target_max = float(train_df[target_variable].max())
        target_range = target_max - target_min

        for _, test_row in test_df.iterrows():
            predicted_scaled = float(model.predict(
                window[np.newaxis, :, :],
                verbose=0
            )[0, 0])
            predictions_scaled.append(predicted_scaled)

            predicted_actual = (
                predicted_scaled * target_range + target_min
                if target_range != 0
                else target_min
            )

            exogenous = scaler.transform(
                pd.DataFrame([{
                    **{feature: test_row[feature] for feature in features},
                    target_variable: predicted_actual
                }])
            )[0]
            window = np.vstack([window[1:], exogenous])

        target_min = float(train_df[target_variable].min())
        target_max = float(train_df[target_variable].max())
        target_range = target_max - target_min

        if target_range == 0:
            predictions = np.full(horizon, target_min)
        else:
            predictions = np.array(predictions_scaled) * target_range + target_min

        predictions = np.maximum(predictions, 0)
        y_test = test_df[target_variable].values

        # ---------------------------------------------------------
        # Train XGBoost comparison model
        # ---------------------------------------------------------
        xgboost_settings = config["forecast"].get("xgboost", {})
        xgboost_model = XGBRegressor(
            n_estimators=int(xgboost_settings.get("n_estimators", 100)),
            learning_rate=float(xgboost_settings.get("learning_rate", 0.05)),
            max_depth=int(xgboost_settings.get("max_depth", 5)),
            random_state=42,
            objective="reg:squarederror"
        )
        xgboost_model.fit(
            train_df[features],
            train_df[target_variable]
        )
        xgboost_predictions = np.maximum(
            xgboost_model.predict(test_df[features]),
            0
        )

        # ---------------------------------------------------------
        # 14. Create forecast output
        # ---------------------------------------------------------
        recent_dates = (
            df["time"]
            .tail(horizon)
            .dt.strftime("%Y-%m-%d")
            .tolist()
        )

        forecast_series = [
            {
                "period": date,
                "predicted_units": round(
                    float(pred),
                    2
                )
            }
            for date, pred in zip(
                recent_dates,
                predictions
            )
        ]

        xgboost_forecast_series = [
            {
                "period": date,
                "predicted_units": round(
                    float(pred),
                    2
                )
            }
            for date, pred in zip(
                recent_dates,
                xgboost_predictions
            )
        ]

        # ---------------------------------------------------------
        # 15. Calculate summary metrics
        # ---------------------------------------------------------
        avg_baseline = float(
            y_test.mean()
        )

        avg_predicted = float(
            np.mean(predictions)
        )

        if avg_baseline != 0:
            pct_change = round(
                (
                    (avg_predicted - avg_baseline)
                    / avg_baseline
                ) * 100,
                2
            )
        else:
            pct_change = None

        # ---------------------------------------------------------
        # 16. Evaluation metrics
        # ---------------------------------------------------------
        lstm_metrics = calculate_forecast_metrics(y_test, predictions)
        xgboost_metrics = calculate_forecast_metrics(
            y_test,
            xgboost_predictions
        )

        # ---------------------------------------------------------
        # 17. Return result
        # ---------------------------------------------------------
        return {
            "status": "success",
            "forecast_level": f_level,
            "category": category,
            "target_variable": target_variable,
            "forecast_horizon": horizon,
            "model_used": "LSTM-RNN",
            "comparison_model": "XGBRegressor",

            "summary_metrics": {
                "historical_avg_units": round(
                    float(df[target_variable].mean()),
                    2
                ),
                "test_avg_units": round(
                    avg_baseline,
                    2
                ),
                "forecasted_avg_units": round(
                    avg_predicted,
                    2
                ),
                "expected_volume_change_pct": pct_change,
                "rmse": lstm_metrics["rmse"],
                "mape_pct": lstm_metrics["mape_pct"],
                "wape_pct": lstm_metrics["wape_pct"],
                "lstm": lstm_metrics,
                "xgboost": {
                    "forecasted_avg_units": round(
                        float(np.mean(xgboost_predictions)),
                        2
                    ),
                    **xgboost_metrics
                }
            },

            "detailed_forecast": forecast_series,
            "xgboost_forecast": xgboost_forecast_series
        }

    except Exception as e:

        return {
            "status": "error",
            "error": f"Forecasting failed: {str(e)}"
        }

@mcp.tool()
def executive_share_risk(
    upc: int,
    forecast_weeks: int = 13,
    adverse_price_change_pct: float = 5.0
) -> dict:
    """
    Build an executive market-share risk assessment for a UPC.

    Combines price elasticity, market share and competitor position, category
    demand forecasting, and a hypothetical adverse price scenario. The result
    summarizes the strongest near-term share threats and is intended for
    conversational executive analytics.

    Args:
        upc: UPC/product identifier.
        forecast_weeks: Category demand forecast horizon in weeks.
        adverse_price_change_pct: Hypothetical signed target UPC price change
            used in the demand-transfer scenario.

    Returns:
        Dictionary containing the UPC risk level, numeric risk score, top
        threats, supporting tool results, and recommended executive actions.
    """
    if upc is None:
        return {"status": "error", "error": "upc is required."}
    if forecast_weeks <= 0:
        return {
            "status": "error",
            "error": "forecast_weeks must be greater than zero.",
        }
    if not np.isfinite(adverse_price_change_pct):
        return {
            "status": "error",
            "error": "adverse_price_change_pct must be finite.",
        }

    share_result = calculate_market_share(upc)
    if share_result.get("status") != "success":
        return share_result

    elasticity_result = calculate_price_elasticity(upc)
    elasticity = elasticity_result.get("multivariate_ped_elasticity")

    forecast_result = _forecast_demand(
        f_level="category",
        category=share_result["category"],
        N=forecast_weeks,
    )

    transfer_result = None
    if elasticity is not None:
        transfer_result = demand_transfer(
            target_upc=upc,
            price_change_pct=adverse_price_change_pct,
            elasticity=float(elasticity),
        )

    market_share = share_result["market_share"]
    unit_share = market_share.get("unit_share_pct")
    dollar_share = market_share.get("dollar_share_pct")
    unit_rank = market_share.get("category_unit_rank")
    dollar_rank = market_share.get("category_dollar_rank")
    unit_yoy = share_result.get("unit_sales_yoy_growth_pct")
    dollar_yoy = share_result.get("dollar_sales_yoy_growth_pct")

    competitors = share_result.get("competitors", {})
    external_competitors = competitors.get("external", {}).get("list", [])
    internal_competitors = competitors.get("internal", {}).get("list", [])
    top_external = sorted(
        external_competitors,
        key=lambda item: item.get("unit_share_pct") or 0,
        reverse=True,
    )[:3]
    top_internal = sorted(
        internal_competitors,
        key=lambda item: item.get("unit_share_pct") or 0,
        reverse=True,
    )[:3]

    risk_score = 0
    threats = []
    recommendations = []

    if unit_yoy is not None and unit_yoy < 0:
        risk_score += 25
        threats.append({
            "type": "declining_unit_sales",
            "severity": "high",
            "message": f"Unit sales declined {abs(unit_yoy):.2f}% YoY.",
        })
        recommendations.append(
            "Investigate promotion, price, and distribution support."
        )
    elif unit_yoy is not None:
        recommendations.append(
            "Protect recent unit-sales momentum with targeted promotion."
        )

    if dollar_yoy is not None and dollar_yoy < 0:
        risk_score += 15
        threats.append({
            "type": "declining_dollar_sales",
            "severity": "medium",
            "message": f"Dollar sales declined {abs(dollar_yoy):.2f}% YoY.",
        })

    if unit_rank is not None and unit_rank >= 5:
        risk_score += 20
        threats.append({
            "type": "weak_category_rank",
            "severity": "medium",
            "message": f"The UPC ranks #{unit_rank} in category unit sales.",
        })
        recommendations.append(
            "Prioritize SKU, shelf, distribution, or assortment actions."
        )

    if elasticity is not None and abs(float(elasticity)) > 1:
        risk_score += 15
        threats.append({
            "type": "elastic_pricing",
            "severity": "high",
            "message": (
                f"Estimated elasticity is {float(elasticity):.3f}, "
                "indicating relatively price-sensitive demand."
            ),
        })
        recommendations.append(
            "Review price increases carefully and model promotion alternatives."
        )

    forecast_expected_change = None
    if forecast_result.get("status") == "success":
        forecast_expected_change = forecast_result["summary_metrics"].get(
            "expected_volume_change_pct"
        )
        if forecast_expected_change is not None and forecast_expected_change < 0:
            risk_score += 25
            threats.append({
                "type": "category_demand_decline",
                "severity": "high",
                "message": (
                    f"Category forecast indicates "
                    f"{forecast_expected_change:.2f}% expected volume change."
                ),
            })

    if top_external:
        leader = top_external[0]
        leader_share = leader.get("unit_share_pct")
        if leader_share is not None:
            risk_score += 15
            threats.append({
                "type": "external_competitor_pressure",
                "severity": "medium",
                "message": (
                    f"Top external UPC {leader['upc']} has "
                    f"{leader_share:.2f}% category unit share."
                ),
            })
            recommendations.append(
                "Monitor competitor pricing, promotion, and distribution."
            )

    if transfer_result and transfer_result.get("status") == "success":
        transfer = transfer_result["demand_transfer"]
        external_transfer = transfer.get("external_transfer_pct")
        internal_cannibalization = transfer.get(
            "internal_cannibalization_pct"
        )
        if (
            external_transfer is not None
            and external_transfer > (internal_cannibalization or 0)
        ):
            risk_score += 10
            threats.append({
                "type": "external_demand_exposure",
                "severity": "medium",
                "message": (
                    f"The {adverse_price_change_pct:.2f}% adverse price "
                    "scenario has more estimated external transfer exposure "
                    "than internal cannibalization."
                ),
            })

    risk_score = min(risk_score, 100)
    if risk_score >= 70:
        risk_level = "high"
    elif risk_score >= 40:
        risk_level = "medium"
    else:
        risk_level = "low"

    if not recommendations:
        recommendations = [
            "Maintain current strategy and monitor share monthly."
        ]

    return {
        "status": "success",
        "upc": int(upc),
        "description": share_result["description"],
        "manufacturer": share_result["manufacturer"],
        "category": share_result["category"],
        "subcategory": share_result["subcategory"],
        "analysis_scope": (
            f"Historical share plus a {forecast_weeks}-week category "
            "demand scenario"
        ),
        "risk_assessment": {
            "risk_level": risk_level,
            "risk_score": risk_score,
            "threat_count": len(threats),
            "top_threats": threats,
            "recommendations": recommendations[:5],
        },
        "share_snapshot": {
            "unit_share_pct": unit_share,
            "dollar_share_pct": dollar_share,
            "category_unit_rank": unit_rank,
            "category_dollar_rank": dollar_rank,
            "unit_sales_yoy_growth_pct": unit_yoy,
            "dollar_sales_yoy_growth_pct": dollar_yoy,
        },
        "competitive_snapshot": {
            "top_external_competitors": top_external,
            "top_internal_competitors": top_internal,
        },
        "elasticity": elasticity_result,
        "forecast": forecast_result,
        "adverse_price_scenario": transfer_result,
        "forecast_expected_volume_change_pct": forecast_expected_change,
    }


@mcp.tool()
def demand_transfer(
    target_upc: int,
    price_change_pct: float,
    elasticity: float
) -> dict:
    """
    Estimate demand transfer and cannibalization after a UPC price change.

    Uses a constant-elasticity scenario:
        predicted_units = baseline_units * (1 + price_change_pct / 100)
                          ** elasticity

    Volume change is allocated across category UPC competitors using historical
    unit-share weights. Competitors with the target UPC's manufacturer are
    classified as internal recipients/sources; other manufacturers are external.

    Args:
        target_upc: UPC whose price is changing.
        price_change_pct: Signed percentage price change, such as 10 or -15.
        elasticity: Constant price elasticity, typically negative.

    Returns:
        Dictionary containing baseline/predicted units, incremental or
        cannibalized volume, internal/external transfer totals, and ranked
        UPC-level recipient/source lists.
    """
    if target_upc is None:
        return {
            "status": "error",
            "error": "target_upc is required.",
        }
    if not np.isfinite(price_change_pct) or price_change_pct <= -100:
        return {
            "status": "error",
            "error": "price_change_pct must be greater than -100.",
        }
    if not np.isfinite(elasticity):
        return {
            "status": "error",
            "error": "elasticity must be a finite number.",
        }

    try:
        df = load_data()
    except Exception as exc:
        return {
            "status": "error",
            "error": f"Unable to read data file: {exc}",
        }

    required_columns = {
        "UPC",
        "UNITS",
        "SPEND",
        "CATEGORY",
        "SUB_CATEGORY",
        "WEEK_END_DATE",
        "MANUFACTURER",
        "DESCRIPTION",
    }
    missing_columns = sorted(required_columns.difference(df.columns))
    if missing_columns:
        return {
            "status": "error",
            "error": f"Missing required columns: {missing_columns}",
        }

    df = df.copy()
    df["UPC"] = pd.to_numeric(df["UPC"], errors="coerce")
    df["UNITS"] = pd.to_numeric(df["UNITS"], errors="coerce")
    df["SPEND"] = pd.to_numeric(df["SPEND"], errors="coerce")
    df["WEEK_END_DATE"] = pd.to_datetime(
        df["WEEK_END_DATE"],
        errors="coerce",
    )
    df = df.dropna(
        subset=[
            "UPC",
            "UNITS",
            "SPEND",
            "CATEGORY",
            "WEEK_END_DATE",
        ]
    )

    target_data = df[df["UPC"] == target_upc].copy()
    if target_data.empty:
        return {
            "status": "error",
            "error": f"No observations found for UPC {target_upc}",
        }

    target_data = target_data.sort_values("WEEK_END_DATE")
    category = str(target_data["CATEGORY"].iloc[0]).strip()
    subcategory = str(target_data["SUB_CATEGORY"].iloc[0]).strip()
    manufacturer = str(target_data["MANUFACTURER"].iloc[0]).strip()
    description = str(target_data["DESCRIPTION"].iloc[0]).strip()

    market_data = df[
        df["CATEGORY"].astype(str).str.strip().str.upper()
        == category.upper()
    ].copy()

    category_totals = (
        market_data.groupby("UPC", as_index=False)
        .agg(
            units=("UNITS", "sum"),
            spend=("SPEND", "sum"),
            manufacturer=("MANUFACTURER", "first"),
            description=("DESCRIPTION", "first"),
        )
    )
    category_totals = category_totals[
        category_totals["UPC"] != target_upc
    ].copy()

    if category_totals.empty:
        return {
            "status": "error",
            "error": f"No competitor UPCs found in category {category}",
        }

    recent_date = target_data["WEEK_END_DATE"].max()
    baseline_row = target_data[target_data["WEEK_END_DATE"] == recent_date]
    baseline_units = float(baseline_row["UNITS"].sum())
    baseline_spend = float(baseline_row["SPEND"].sum())

    if baseline_units <= 0:
        return {
            "status": "error",
            "error": f"UPC {target_upc} has no positive baseline units.",
        }

    price_multiplier = (1 + price_change_pct / 100) ** elasticity
    predicted_units = baseline_units * price_multiplier
    volume_change = predicted_units - baseline_units
    volume_change = max(volume_change, 0) if volume_change > 0 else volume_change
    scenario_units = abs(volume_change)

    if scenario_units == 0:
        recipient_list = []
    else:
        category_totals["units"] = category_totals["units"].clip(lower=0)
        unit_weight_total = float(category_totals["units"].sum())

        if unit_weight_total == 0:
            recipient_list = []
        else:
            category_totals["allocation_share"] = (
                category_totals["units"] / unit_weight_total
            )
            category_totals["estimated_transferred_units"] = (
                scenario_units * category_totals["allocation_share"]
            )
            category_totals["relationship"] = np.where(
                category_totals["manufacturer"].fillna("").astype(str).str.strip().str.upper()
                == manufacturer.upper(),
                "internal",
                "external",
            )
            category_totals = category_totals.sort_values(
                "estimated_transferred_units",
                ascending=False,
            )

            recipient_list = [
                {
                    "upc": int(row.UPC),
                    "description": (
                        str(row.description)
                        if pd.notna(row.description)
                        else f"UPC {int(row.UPC)}"
                    ),
                    "manufacturer": (
                        str(row.manufacturer)
                        if pd.notna(row.manufacturer)
                        else None
                    ),
                    "relationship": str(row.relationship),
                    "estimated_transferred_units": round(
                        float(row.estimated_transferred_units),
                        2,
                    ),
                    "allocation_pct": round(
                        float(row.allocation_share * 100),
                        2,
                    ),
                }
                for row in category_totals.itertuples(index=False)
            ]

    internal_units = sum(
        item["estimated_transferred_units"]
        for item in recipient_list
        if item["relationship"] == "internal"
    )
    external_units = sum(
        item["estimated_transferred_units"]
        for item in recipient_list
        if item["relationship"] == "external"
    )

    external_comp = list(dict.fromkeys(
        comp["manufacturer"]
        for comp in recipient_list
        if comp["relationship"] == "external"
        and comp.get("manufacturer")
    ))

    if volume_change < 0:
        category_effect = "cannibalization_or_transfer"
        outcome = "lost from target"
    elif volume_change > 0:
        category_effect = "incremental_target_demand"
        outcome = "gained by target"
    else:
        category_effect = "no_volume_change"
        outcome = "unchanged"

    internal_cannibalization_pct = (
        internal_units / scenario_units * 100
        if scenario_units != 0
        else 0.0
    )
    external_transfer_pct = (
        external_units / scenario_units * 100
        if scenario_units != 0
        else 0.0
    )

    return {
        "status": "success",
        "target_upc": int(target_upc),
        "description": description,
        "manufacturer": manufacturer,
        "category": category,
        "subcategory": subcategory,
        "scenario": {
            "price_change_pct": round(float(price_change_pct), 2),
            "elasticity": round(float(elasticity), 4),
            "baseline_period": recent_date.strftime("%Y-%m-%d"),
        },
        "baseline_units": round(baseline_units, 2),
        "baseline_spend": round(baseline_spend, 2),
        "predicted_units": round(predicted_units, 2),
        "volume_change_units": round(volume_change, 2),
        "volume_change_pct": round(
            volume_change / baseline_units * 100,
            2,
        ),
        "category_effect": category_effect,
        "outcome": outcome,
        "demand_transfer": {
            "internal_cannibalization_units": round(internal_units, 2),
            "external_transfer_units": round(external_units, 2),
            "internal_cannibalization_pct": round(
                internal_cannibalization_pct,
                2,
            ),
            "external_transfer_pct": round(external_transfer_pct, 2),
        },
        "recipients_or_sources": recipient_list,
        "external_competitors": external_comp,
    }


@mcp.tool()
def analyze_base_unit_sales(
    category: str | None,
    upc: int,
    subcategory: str | None = None,
) -> dict:
    """
    Explain UPC-level base unit sales using Ridge regression and SHAP values.

    The model uses exactly the latest 104 distinct weeks after category and UPC
    filtering. The 104 weeks are split into the latest 52-week CY period and
    the preceding 52-week YA period. Weekly store observations are aggregated
    to a UPC-week series.
    Features include price, base price, discount depth, promotions, visits,
    households, lagged sales, rolling sales, trend, and seasonality.

    Args:
        category: Optional category name, matched case-insensitively. If omitted,
            the category is inferred from the UPC.
        upc: UPC/product identifier.
        subcategory: Optional subcategory filter.

    Returns:
        Dictionary containing model quality, coefficients, mean absolute SHAP
        contribution, directional SHAP impact, and baseline feature values.
        Returns an error if fewer than 104 valid modeling weeks are available.
    """
    try:
        df = load_data()
    except Exception as exc:
        return {"status": "error", "error": f"Unable to read data file: {exc}"}

    if df.empty:
        return {"status": "error", "error": "Dataset is empty."}

    required_columns = {
        "WEEK_END_DATE",
        "UPC",
        "UNITS",
        "SPEND",
        "CATEGORY",
    }
    missing_columns = sorted(required_columns.difference(df.columns))
    if missing_columns:
        return {
            "status": "error",
            "error": f"Missing required columns: {missing_columns}",
        }
    try:
        scoped = df.copy()
        scoped["UPC"] = pd.to_numeric(scoped["UPC"], errors="coerce")
        scoped["UNITS"] = pd.to_numeric(scoped["UNITS"], errors="coerce")
        scoped["SPEND"] = pd.to_numeric(scoped["SPEND"], errors="coerce")
        scoped["WEEK_END_DATE"] = pd.to_datetime(
            scoped["WEEK_END_DATE"],
            errors="coerce",
        )
        scoped = scoped.dropna(
            subset=["UPC", "UNITS", "SPEND", "CATEGORY", "WEEK_END_DATE"]
        )

        if category is not None:
            category = str(category).strip()
            category_key = category.upper()
            scoped = scoped[
                scoped["CATEGORY"].astype(str).str.strip().str.upper()
                == category_key
            ].copy()
        else:
            upc_rows = scoped[scoped["UPC"] == int(upc)]
            if upc_rows.empty:
                return {
                    "status": "error",
                    "error": f"No observations found for UPC {upc}.",
                }
            category = str(upc_rows["CATEGORY"].iloc[0]).strip()
            scoped = scoped[
                scoped["CATEGORY"].astype(str).str.strip().str.upper()
                == category.upper()
            ].copy()
        if scoped.empty:
            available = sorted(
                df["CATEGORY"].dropna().astype(str).str.strip().unique()
            )
            return {
                "status": "error",
                "error": (
                    f"No observations found for category '{category}'. "
                    f"Available categories: {available}"
                ),
            }

        category_label = str(
            scoped["CATEGORY"].dropna().astype(str).str.strip().iloc[0]
        )

        if subcategory is not None:
            subcategory = str(subcategory).strip() or None
        if subcategory:
            if "SUB_CATEGORY" not in scoped.columns:
                return {
                    "status": "error",
                    "error": "SUB_CATEGORY column not found in dataset.",
                }
            scoped = scoped[
                scoped["SUB_CATEGORY"].astype(str).str.strip().str.upper()
                == subcategory.upper()
            ].copy()
            if scoped.empty:
                return {
                    "status": "error",
                    "error": (
                        f"No observations found for subcategory '{subcategory}' "
                        f"in category '{category_label}'."
                    ),
                }

        scoped = scoped[scoped["UPC"] == int(upc)].copy()
        if scoped.empty:
            return {
                "status": "error",
                "error": f"No observations found for UPC {upc} in category '{category_label}'.",
            }

        description = (
            str(scoped["DESCRIPTION"].iloc[0])
            if "DESCRIPTION" in scoped.columns
            and pd.notna(scoped["DESCRIPTION"].iloc[0])
            else f"UPC {upc}"
        )
        manufacturer = (
            str(scoped["MANUFACTURER"].iloc[0])
            if "MANUFACTURER" in scoped.columns
            and pd.notna(scoped["MANUFACTURER"].iloc[0])
            else None
        )

        agg_spec = {
            "UNITS": "sum",
            "SPEND": "sum",
        }
        for column, output_name in (
            ("PRICE", "PRICE"),
            ("BASE_PRICE", "BASE_PRICE"),
            ("FEATURE", "FEATURE"),
            ("DISPLAY", "DISPLAY"),
            ("TPR_ONLY", "TPR_ONLY"),
            ("VISITS", "VISITS"),
            ("HHS", "HHS"),
        ):
            if column in scoped.columns:
                agg_spec[output_name] = (
                    "mean" if column not in ("FEATURE", "DISPLAY", "TPR_ONLY")
                    else "max"
                )

        weekly = (
            scoped.groupby("WEEK_END_DATE", as_index=False)
            .agg(agg_spec)
            .sort_values("WEEK_END_DATE")
            .reset_index(drop=True)
        )

        unique_weeks = int(weekly["WEEK_END_DATE"].nunique())
        if unique_weeks < 104:
            return {
                "status": "error",
                "error": (
                    f"Insufficient history for UPC {upc}. "
                    f"Found {unique_weeks} weeks; at least 104 weeks are required."
                ),
                "required_weeks": 104,
                "available_weeks": unique_weeks,
            }

        weekly = (
            weekly.sort_values("WEEK_END_DATE")
            .tail(104)
            .reset_index(drop=True)
        )

        numeric_columns = [
            column for column in (
                "PRICE",
                "BASE_PRICE",
                "FEATURE",
                "DISPLAY",
                "TPR_ONLY",
                "VISITS",
                "HHS",
            )
            if column in weekly.columns
        ]
        for column in numeric_columns:
            weekly[column] = pd.to_numeric(
                weekly[column],
                errors="coerce",
            )

        weekly = weekly.ffill().bfill()
        weekly["DISCOUNT_DEPTH"] = np.where(
            weekly["BASE_PRICE"] > 0
            if "BASE_PRICE" in weekly.columns
            else False,
            (weekly["BASE_PRICE"] - weekly["PRICE"]) / weekly["BASE_PRICE"]
            if "BASE_PRICE" in weekly.columns and "PRICE" in weekly.columns
            else 0.0,
            0.0,
        )
        weekly["IS_PROMO"] = (
            weekly[
                [column for column in ("FEATURE", "DISPLAY", "TPR_ONLY")
                 if column in weekly.columns]
            ].fillna(0).gt(0).any(axis=1)
            if any(column in weekly.columns for column in ("FEATURE", "DISPLAY", "TPR_ONLY"))
            else pd.Series(False, index=weekly.index)
        ).astype(int)

        weekly["UNIT_LAG_1"] = weekly["UNITS"].shift(1)
        weekly["UNIT_LAG_4"] = weekly["UNITS"].shift(4)
        weekly["ROLLING_UNITS_4"] = (
            weekly["UNITS"].shift(1).rolling(4).mean()
        )
        weekly["ROLLING_UNITS_12"] = (
            weekly["UNITS"].shift(1).rolling(12).mean()
        )
        weekly["UNIT_LAG_1"] = weekly["UNIT_LAG_1"].bfill()
        weekly["UNIT_LAG_4"] = weekly["UNIT_LAG_4"].bfill()
        weekly["ROLLING_UNITS_4"] = weekly["ROLLING_UNITS_4"].bfill()
        weekly["ROLLING_UNITS_12"] = weekly["ROLLING_UNITS_12"].bfill()

        week_number = weekly["WEEK_END_DATE"].dt.isocalendar().week.astype(float)
        weekly["WEEK_SIN"] = np.sin(2 * np.pi * week_number / 52)
        weekly["WEEK_COS"] = np.cos(2 * np.pi * week_number / 52)
        weekly["TREND"] = np.arange(len(weekly), dtype=float)

        feature_columns = []
        for column in (
            "PRICE",
            "BASE_PRICE",
            "DISCOUNT_DEPTH",
            "IS_PROMO",
            "FEATURE",
            "DISPLAY",
            "TPR_ONLY",
            "VISITS",
            "HHS",
            "UNIT_LAG_1",
            "UNIT_LAG_4",
            "ROLLING_UNITS_4",
            "ROLLING_UNITS_12",
            "WEEK_SIN",
            "WEEK_COS",
            "TREND",
        ):
            if column in weekly.columns:
                feature_columns.append(column)

        model_data = weekly.dropna(
            subset=["UNITS"] + feature_columns
        ).copy()
        if len(model_data) != 104:
            return {
                "status": "error",
                "error": (
                    f"Insufficient complete modeling rows for UPC {upc}. "
                    f"Found {len(model_data)} in the latest 104-week window."
                ),
                "required_weeks": 104,
                "available_weeks": len(model_data),
            }

        ya_data = model_data.iloc[:52].copy()
        cy_data = model_data.iloc[52:].copy()

        def fit_period(period_data: pd.DataFrame) -> dict:
            X_period = period_data[feature_columns]
            y_period = period_data["UNITS"].astype(float)

            model = Pipeline([
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=1.0)),
            ])
            model.fit(X_period, y_period)

            predictions = model.predict(X_period)
            explained = model.named_steps["ridge"]
            scaler = model.named_steps["scaler"]
            original_coefficients = explained.coef_ / scaler.scale_

            shap_contributions = []
            expected_units = float(y_period.mean())
            try:
                import shap
                scaler_matrix = scaler.transform(X_period)
                shap_explainer = shap.LinearExplainer(
                    explained,
                    scaler_matrix,
                )
                shap_values = np.asarray(
                    shap_explainer.shap_values(scaler_matrix)
                )
                expected_units = float(
                    np.asarray(shap_explainer.expected_value).reshape(-1)[0]
                )

                mean_absolute = np.abs(shap_values).mean(axis=0)
                mean_signed = shap_values.mean(axis=0)
                positive_count = np.sum(shap_values > 0, axis=0)
                negative_count = np.sum(shap_values < 0, axis=0)
                total_absolute = float(mean_absolute.sum())

                for column, abs_value, signed_value, positive, negative in zip(
                    feature_columns,
                    mean_absolute,
                    mean_signed,
                    positive_count,
                    negative_count,
                ):
                    shap_contributions.append({
                        "feature": column,
                        "mean_absolute_shap_units": round(float(abs_value), 2),
                        "mean_signed_shap_units": round(float(signed_value), 2),
                        "contribution_share_pct": round(
                            float(abs_value / total_absolute * 100)
                            if total_absolute != 0
                            else 0.0,
                            2,
                        ),
                        "positive_impact_weeks": int(positive),
                        "negative_impact_weeks": int(negative),
                        "average_feature_value": round(
                            float(X_period[column].mean()),
                            4,
                        ),
                    })
            except Exception as exc:
                logger.warning("SHAP attribution unavailable: %s", exc)
                coefficient_importance = np.abs(original_coefficients)
                total_importance = float(coefficient_importance.sum())
                for column, coefficient, importance in zip(
                    feature_columns,
                    original_coefficients,
                    coefficient_importance,
                ):
                    shap_contributions.append({
                        "feature": column,
                        "coefficient_units_per_feature_unit": round(
                            float(coefficient),
                            4,
                        ),
                        "contribution_share_pct": round(
                            float(importance / total_importance * 100)
                            if total_importance != 0
                            else 0.0,
                            2,
                        ),
                        "average_feature_value": round(
                            float(X_period[column].mean()),
                            4,
                        ),
                    })

            shap_contributions.sort(
                key=lambda item: item.get(
                    "mean_absolute_shap_units",
                    item.get("contribution_share_pct", 0),
                ),
                reverse=True,
            )

            return {
                "model_quality": {
                    "r_squared": round(
                        float(r2_score(y_period, predictions)),
                        4,
                    ),
                    "rmse_units": round(
                        float(np.sqrt(mean_squared_error(y_period, predictions))),
                        2,
                    ),
                    "mae_units": round(
                        float(mean_absolute_error(y_period, predictions)),
                        2,
                    ),
                    "model_weeks": len(period_data),
                },
                "baseline": {
                    "average_actual_units": round(float(y_period.mean()), 2),
                    "shap_expected_units": round(expected_units, 2),
                    "total_units": round(float(y_period.sum()), 2),
                },
                "feature_contributions": shap_contributions,
                "coefficients": [
                    {
                        "feature": column,
                        "coefficient": round(float(coefficient), 6),
                        "interpretation": (
                            "positive association with unit sales"
                            if coefficient > 0
                            else "negative association with unit sales"
                            if coefficient < 0
                            else "no linear association"
                        ),
                    }
                    for column, coefficient in zip(
                        feature_columns,
                        original_coefficients,
                    )
                ],
            }

        ya_result = fit_period(ya_data)
        cy_result = fit_period(cy_data)

        ya_contributions = {
            item["feature"]: item
            for item in ya_result["feature_contributions"]
        }
        cy_contributions = {
            item["feature"]: item
            for item in cy_result["feature_contributions"]
        }
        contribution_comparison = []
        for feature in feature_columns:
            ya_item = ya_contributions.get(feature, {})
            cy_item = cy_contributions.get(feature, {})
            ya_absolute = ya_item.get("mean_absolute_shap_units")
            cy_absolute = cy_item.get("mean_absolute_shap_units")
            ya_signed = ya_item.get("mean_signed_shap_units")
            cy_signed = cy_item.get("mean_signed_shap_units")
            contribution_comparison.append({
                "feature": feature,
                "ya_mean_absolute_shap_units": (
                    round(float(ya_absolute), 2)
                    if ya_absolute is not None
                    else None
                ),
                "cy_mean_absolute_shap_units": (
                    round(float(cy_absolute), 2)
                    if cy_absolute is not None
                    else None
                ),
                "absolute_change_units": (
                    round(float(cy_absolute - ya_absolute), 2)
                    if ya_absolute is not None and cy_absolute is not None
                    else None
                ),
                "ya_mean_signed_shap_units": (
                    round(float(ya_signed), 2)
                    if ya_signed is not None
                    else None
                ),
                "cy_mean_signed_shap_units": (
                    round(float(cy_signed), 2)
                    if cy_signed is not None
                    else None
                ),
                "signed_change_units": (
                    round(float(cy_signed - ya_signed), 2)
                    if ya_signed is not None and cy_signed is not None
                    else None
                ),
            })

        contribution_comparison.sort(
            key=lambda item: abs(item["absolute_change_units"] or 0),
            reverse=True,
        )

        ya_units = float(ya_data["UNITS"].sum())
        cy_units = float(cy_data["UNITS"].sum())
        unit_growth_pct = (
            (cy_units - ya_units) / ya_units * 100
            if ya_units != 0
            else None
        )

        return {
            "status": "success",
            "upc": int(upc),
            "description": description,
            "manufacturer": manufacturer,
            "category": category_label,
            "subcategory": subcategory,
            "model": "Ridge Regression with SHAP Linear Attribution",
            "target": "UNITS",
            "minimum_weeks": 104,
            "modeled_weeks": 104,
            "period_split": {
                "ya_weeks": 52,
                "cy_weeks": 52,
            },
            "available_weeks": unique_weeks,
            "model_rows": len(model_data),
            "analysis_period": {
                "start": model_data["WEEK_END_DATE"].min().strftime("%Y-%m-%d"),
                "end": model_data["WEEK_END_DATE"].max().strftime("%Y-%m-%d"),
            },
            "ya_period": {
                "start": ya_data["WEEK_END_DATE"].min().strftime("%Y-%m-%d"),
                "end": ya_data["WEEK_END_DATE"].max().strftime("%Y-%m-%d"),
                "model_quality": ya_result["model_quality"],
                "baseline": ya_result["baseline"],
                "feature_contributions": ya_result["feature_contributions"],
                "coefficients": ya_result["coefficients"],
            },
            "cy_period": {
                "start": cy_data["WEEK_END_DATE"].min().strftime("%Y-%m-%d"),
                "end": cy_data["WEEK_END_DATE"].max().strftime("%Y-%m-%d"),
                "model_quality": cy_result["model_quality"],
                "baseline": cy_result["baseline"],
                "feature_contributions": cy_result["feature_contributions"],
                "coefficients": cy_result["coefficients"],
            },
            "ya_to_cy_comparison": {
                "ya_total_units": round(ya_units, 2),
                "cy_total_units": round(cy_units, 2),
                "unit_growth_pct": (
                    round(unit_growth_pct, 2)
                    if unit_growth_pct is not None
                    else None
                ),
                "feature_contribution_changes": contribution_comparison,
            },
            "features_used": feature_columns,
        }

    except Exception as exc:
        logger.exception("UPC base-unit-sales analysis failed")
        return {
            "status": "error",
            "error": f"Base unit-sales analysis failed: {str(exc)}",
        }


@mcp.tool()
def price_tiering(
    category: str,
    subcategory: str | None = None,
    n_tiers: int = 3,
    include_products: bool = False,
) -> dict:
    """
    Group a category's UPCs into price tiers and summarize each tier.

    UPCs are ranked by average unit price (total SPEND divided by total UNITS)
    over the available period and split into roughly equal-sized tiers using
    UPC-count quantiles. Each tier reports its price band, unit and dollar
    shares, average price, discount depth, promotional unit share, and top
    SKUs by spend. Adjacent-tier price gaps and a premium-vs-value gap are
    also included.

    Args:
        category: Category name, matched case-insensitively (e.g. "COLD CEREAL").
        subcategory: Optional subcategory filter within the category, matched
            case-insensitively (e.g. "KIDS CEREAL").
        n_tiers: Number of price tiers to create, between 2 and 5. Defaults to
            3 (Value, Mainstream, Premium). If fewer UPCs exist than requested
            tiers, the tier count is reduced to the number of UPCs.
        include_products: When True, include the full UPC-to-tier mapping in
            the "products" list. Defaults to False to keep the response
            compact; tier summaries and top SKUs by spend are always returned.

    Returns:
        Dictionary containing scope metadata, overall totals, per-tier metrics
        (including top SKUs by spend), and adjacent-tier price gaps. The full
        UPC-to-tier mapping is included only when include_products is True.
        Returns an error dictionary on invalid inputs or if no matching data
        is found.
    """
    try:
        df = load_data()
    except Exception as exc:
        return {"status": "error", "error": f"Unable to read data file: {exc}"}

    if df.empty:
        return {"status": "error", "error": "Dataset is empty."}

    required_columns = {"UPC", "UNITS", "SPEND", "CATEGORY"}
    missing_columns = sorted(required_columns.difference(df.columns))
    if missing_columns:
        return {
            "status": "error",
            "error": f"Missing required columns: {missing_columns}",
        }

    if not isinstance(category, str) or not category.strip():
        return {"status": "error", "error": "category is required."}

    if isinstance(n_tiers, bool) or not isinstance(n_tiers, (int, np.integer)):
        return {"status": "error", "error": "n_tiers must be an integer."}
    n_tiers = int(n_tiers)
    if n_tiers < 2 or n_tiers > 5:
        return {
            "status": "error",
            "error": "n_tiers must be between 2 and 5.",
        }

    if subcategory is not None:
        subcategory = str(subcategory).strip() or None

    try:
        scoped = df.copy()
        scoped["UPC"] = pd.to_numeric(scoped["UPC"], errors="coerce")
        scoped["UNITS"] = pd.to_numeric(scoped["UNITS"], errors="coerce")
        scoped["SPEND"] = pd.to_numeric(scoped["SPEND"], errors="coerce")
        scoped = scoped.dropna(subset=["UPC", "UNITS", "SPEND", "CATEGORY"])

        category_key = category.strip().upper()
        scoped = scoped[
            scoped["CATEGORY"].astype(str).str.strip().str.upper()
            == category_key
        ].copy()
        if scoped.empty:
            available = sorted(
                df["CATEGORY"].dropna().astype(str).str.strip().unique()
            )
            return {
                "status": "error",
                "error": (
                    f"No observations found for category '{category}'. "
                    f"Available categories: {available}"
                ),
            }

        category_label = str(scoped["CATEGORY"].astype(str).str.strip().iloc[0])

        subcategory_label = None
        if subcategory is not None:
            if "SUB_CATEGORY" not in scoped.columns:
                return {
                    "status": "error",
                    "error": "SUB_CATEGORY column not found in dataset.",
                }
            scoped = scoped[
                scoped["SUB_CATEGORY"].astype(str).str.strip().str.upper()
                == subcategory.strip().upper()
            ].copy()
            if scoped.empty:
                available_subs = sorted(
                    df.loc[
                        df["CATEGORY"].astype(str).str.strip().str.upper()
                        == category_key,
                        "SUB_CATEGORY",
                    ]
                    .dropna()
                    .astype(str)
                    .str.strip()
                    .unique()
                )
                return {
                    "status": "error",
                    "error": (
                        f"No observations found for subcategory "
                        f"'{subcategory}' in category '{category_label}'. "
                        f"Available subcategories: {available_subs}"
                    ),
                }
            subcategory_label = str(
                scoped["SUB_CATEGORY"].astype(str).str.strip().iloc[0]
            )

        scoped = scoped[(scoped["UNITS"] > 0) & (scoped["SPEND"] >= 0)].copy()
        if scoped.empty:
            return {
                "status": "error",
                "error": "No positive unit sales found for the requested scope.",
            }

        scoped["UPC"] = scoped["UPC"].astype("int64")

        # Derived columns for optional metrics
        if "BASE_PRICE" in scoped.columns:
            scoped["BASE_PRICE"] = pd.to_numeric(
                scoped["BASE_PRICE"], errors="coerce"
            )
            valid_base = scoped["BASE_PRICE"] > 0
            scoped["_BASE_SPEND"] = np.where(
                valid_base, scoped["BASE_PRICE"] * scoped["UNITS"], 0.0
            )
            scoped["_BASE_UNITS"] = np.where(
                valid_base, scoped["UNITS"], 0.0
            )

        promo_cols = [
            col for col in ("FEATURE", "DISPLAY", "TPR_ONLY")
            if col in scoped.columns
        ]
        if promo_cols:
            for col in promo_cols:
                scoped[col] = pd.to_numeric(
                    scoped[col], errors="coerce"
                ).fillna(0)
            is_promo = (scoped[promo_cols] > 0).any(axis=1)
            scoped["_PROMO_UNITS"] = np.where(is_promo, scoped["UNITS"], 0.0)

        agg_spec = {
            "total_units": ("UNITS", "sum"),
            "total_spend": ("SPEND", "sum"),
        }
        for col, target in (
            ("DESCRIPTION", "description"),
            ("MANUFACTURER", "manufacturer"),
            ("SUB_CATEGORY", "subcategory"),
            ("PRODUCT_SIZE", "product_size"),
        ):
            if col in scoped.columns:
                agg_spec[target] = (col, "first")

        if "STORE_ID" in scoped.columns:
            agg_spec["store_count"] = ("STORE_ID", "nunique")
        if "_BASE_SPEND" in scoped.columns:
            agg_spec["base_spend"] = ("_BASE_SPEND", "sum")
            agg_spec["base_units"] = ("_BASE_UNITS", "sum")
        if "_PROMO_UNITS" in scoped.columns:
            agg_spec["promo_units"] = ("_PROMO_UNITS", "sum")

        products = (
            scoped.groupby("UPC", as_index=False)
            .agg(**agg_spec)
            .rename(columns={"UPC": "upc"})
        )

        products["avg_price"] = products["total_spend"] / products["total_units"]
        products = products[products["avg_price"] > 0].copy()
        if products.empty:
            return {
                "status": "error",
                "error": "No UPCs with a positive average unit price were found.",
            }

        if len(products) < 2:
            return {
                "status": "error",
                "error": "At least two UPCs are required to create price tiers.",
            }

        effective_tiers = min(n_tiers, len(products))

        # Rank UPCs by average unit price and split into equal-count tiers
        products = products.sort_values("avg_price", kind="mergesort").reset_index(drop=True)
        products["tier_index"] = (
            (products["avg_price"].rank(method="first") - 1)
            * effective_tiers
            // len(products)
        ).astype(int) + 1

        tier_labels_by_count = {
            2: ["Value", "Premium"],
            3: ["Value", "Mainstream", "Premium"],
            4: ["Value", "Mainstream", "Premium", "Super-Premium"],
            5: ["Economy", "Value", "Mainstream", "Premium", "Super-Premium"],
        }
        tier_labels = tier_labels_by_count[effective_tiers]
        products["tier"] = products["tier_index"].map(
            lambda idx: tier_labels[idx - 1]
        )

        def _round(value, digits=2):
            if value is None:
                return None
            try:
                value = float(value)
            except (TypeError, ValueError):
                return None
            if not np.isfinite(value):
                return None
            return round(value, digits)

        scope_units = float(scoped["UNITS"].sum())
        scope_spend = float(scoped["SPEND"].sum())
        scope_base_spend = (
            float(scoped["_BASE_SPEND"].sum())
            if "_BASE_SPEND" in scoped.columns
            else None
        )
        scope_promo_units = (
            float(scoped["_PROMO_UNITS"].sum())
            if "_PROMO_UNITS" in scoped.columns
            else None
        )
        scope_stores = (
            int(scoped["STORE_ID"].nunique())
            if "STORE_ID" in scoped.columns
            else None
        )
        scope_upcs = int(products["upc"].nunique())

        period = None
        if "WEEK_END_DATE" in scoped.columns:
            dates = pd.to_datetime(scoped["WEEK_END_DATE"], errors="coerce").dropna()
            if not dates.empty:
                period = {
                    "start": dates.min().strftime("%Y-%m-%d"),
                    "end": dates.max().strftime("%Y-%m-%d"),
                }

        tiers = []
        previous_weighted_price = None
        for tier_index in range(1, effective_tiers + 1):
            tier_products = products[products["tier_index"] == tier_index].copy()
            tier_units = float(tier_products["total_units"].sum())
            tier_spend = float(tier_products["total_spend"].sum())
            tier_weighted_price = (
                tier_spend / tier_units if tier_units > 0 else None
            )

            tier_base_spend = (
                float(tier_products["base_spend"].sum())
                if "base_spend" in tier_products.columns
                else None
            )
            tier_promo_units = (
                float(tier_products["promo_units"].sum())
                if "promo_units" in tier_products.columns
                else None
            )
            tier_stores = (
                int(tier_products["store_count"].mean())
                if "store_count" in tier_products.columns
                else None
            )

            tier_products["unit_share_in_tier_pct"] = (
                tier_products["total_units"] / tier_units * 100
                if tier_units > 0
                else 0.0
            )
            top_skus = []
            for row in tier_products.sort_values(
                "total_spend", ascending=False
            ).head(3).itertuples(index=False):
                top_skus.append({
                    "upc": int(row.upc),
                    "description": getattr(row, "description", None),
                    "manufacturer": getattr(row, "manufacturer", None),
                    "avg_price": _round(row.avg_price),
                    "units": _round(row.total_units),
                    "spend": _round(row.total_spend),
                    "unit_share_in_tier_pct": _round(row.unit_share_in_tier_pct),
                })

            gap_vs_previous = None
            if previous_weighted_price is not None and tier_weighted_price is not None:
                gap_vs_previous = {
                    "absolute_price_gap": _round(
                        tier_weighted_price - previous_weighted_price
                    ),
                    "percent_price_gap": _round(
                        (tier_weighted_price / previous_weighted_price - 1) * 100
                    )
                    if previous_weighted_price > 0
                    else None,
                }

            tiers.append({
                "tier_index": tier_index,
                "tier": tier_labels[tier_index - 1],
                "upc_count": int(len(tier_products)),
                "price_min": _round(tier_products["avg_price"].min()),
                "price_max": _round(tier_products["avg_price"].max()),
                "median_upc_price": _round(tier_products["avg_price"].median()),
                "avg_price": _round(tier_weighted_price),
                "units": _round(tier_units),
                "spend": _round(tier_spend),
                "unit_share_pct": _round(
                    tier_units / scope_units * 100 if scope_units else None
                ),
                "dollar_share_pct": _round(
                    tier_spend / scope_spend * 100 if scope_spend else None
                ),
                "promo_unit_share_pct": _round(
                    tier_promo_units / tier_units * 100
                    if tier_promo_units is not None and tier_units > 0
                    else None
                ),
                "avg_discount_depth_pct": _round(
                    (tier_base_spend - tier_spend) / tier_base_spend * 100
                    if tier_base_spend not in (None, 0)
                    else None
                ),
                "avg_stores_per_upc": _round(tier_stores, 1),
                "gap_vs_previous_tier": gap_vs_previous,
                "top_skus_by_spend": top_skus,
            })
            previous_weighted_price = tier_weighted_price

        value_tier = tiers[0]
        premium_tier = tiers[-1]
        premium_vs_value_gap = {
            "absolute_price_gap": _round(
                (premium_tier["avg_price"] or 0) - (value_tier["avg_price"] or 0)
            ),
            "percent_price_gap": _round(
                (premium_tier["avg_price"] / value_tier["avg_price"] - 1) * 100
            )
            if value_tier["avg_price"]
            else None,
        }

        product_rows = []
        for row in products.itertuples(index=False):
            product_rows.append({
                "upc": int(row.upc),
                "description": getattr(row, "description", None),
                "manufacturer": getattr(row, "manufacturer", None),
                "subcategory": getattr(row, "subcategory", None),
                "product_size": getattr(row, "product_size", None),
                "tier_index": int(row.tier_index),
                "tier": row.tier,
                "avg_price": _round(row.avg_price),
                "avg_base_price": _round(
                    row.base_spend / row.base_units
                    if getattr(row, "base_units", 0) and row.base_units > 0
                    else None
                ),
                "discount_depth_pct": _round(
                    (row.base_spend - row.total_spend) / row.base_spend * 100
                    if getattr(row, "base_spend", 0) and row.base_spend > 0
                    else None
                ),
                "units": _round(row.total_units),
                "spend": _round(row.total_spend),
                "unit_share_pct": _round(
                    row.total_units / scope_units * 100 if scope_units else None
                ),
                "dollar_share_pct": _round(
                    row.total_spend / scope_spend * 100 if scope_spend else None
                ),
                "promo_unit_share_pct": _round(
                    row.promo_units / row.total_units * 100
                    if getattr(row, "promo_units", None) is not None
                    and row.total_units > 0
                    else None
                ),
                "store_count": int(row.store_count)
                if getattr(row, "store_count", None) is not None
                else None,
            })

        if isinstance(include_products, str):
            include_products = include_products.strip().lower() in {
                "true", "1", "yes"
            }
        else:
            include_products = bool(include_products)

        result = {
            "status": "success",
            "category": category_label,
            "subcategory": subcategory_label,
            "method": "equal_count_quantiles_by_upc_average_unit_price",
            "scope": {
                "requested_n_tiers": n_tiers,
                "n_tiers": effective_tiers,
                "upc_count": scope_upcs,
                "analysis_period": period,
                "store_count": scope_stores,
            },
            "totals": {
                "units": _round(scope_units),
                "spend": _round(scope_spend),
                "avg_price": _round(
                    scope_spend / scope_units if scope_units else None
                ),
                "promo_unit_share_pct": _round(
                    scope_promo_units / scope_units * 100
                    if scope_promo_units is not None and scope_units > 0
                    else None
                ),
                "avg_discount_depth_pct": _round(
                    (scope_base_spend - scope_spend) / scope_base_spend * 100
                    if scope_base_spend not in (None, 0)
                    else None
                ),
            },
            "premium_vs_value_gap": premium_vs_value_gap,
            "tiers": tiers,
        }
        if include_products:
            result["products"] = product_rows
        return result

    except Exception as exc:
        logger.exception("price_tiering failed")
        return {
            "status": "error",
            "error": f"Price tiering failed: {str(exc)}",
        }


if __name__ == "__main__":
    mcp.run(transport="stdio")