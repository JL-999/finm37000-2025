#!/usr/bin/env python3
"""
Cost-of-Carry Analysis Script

This script answers three questions about cost-of-carry model fit:
1. How well does a single continuously compounded cost-of-carry rate fit gold futures?
2. How well would a constant rate of convenience-adjusted cost-of-carry fit the crude curve?
3. How well does a single continuously compounded cost-of-carry minus convenience yield rate fit corn futures?

All analyses use settlement prices on Thursday 2025-10-30 and futures expirations going out two years.

Usage:
    python analyze_cost_of_carry.py

Dependencies:
    - databento
    - pandas
    - numpy
    - scipy
    - scikit-learn
    - requests
    - openpyxl (optional, for Excel file reading)
    
    Install with: pip install databento pandas numpy scipy scikit-learn requests openpyxl
"""

import datetime
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import r2_score
import requests
from io import BytesIO

import databento as db
from finm37000 import get_all_legs_on

try:
    import openpyxl  # For reading Excel files
except ImportError:
    openpyxl = None


def fit_cost_of_carry(spot_price, futures_prices, times):
    """Fit a single cost-of-carry rate using least squares.
    
    Args:
        spot_price: Spot price (float)
        futures_prices: Array of futures prices
        times: Array of time to expiration in years
        
    Returns:
        tuple: (fitted_rate, r2, rmse, mape, fitted_prices, residuals)
    """
    def objective(r, spot, futures, times):
        """Objective function: sum of squared errors."""
        predicted = spot * np.exp(r * times)
        return np.sum((futures - predicted) ** 2)
    
    # Initial guess: mean implied rate
    initial_rate = np.mean(np.log(futures_prices / spot_price) / times)
    
    result = minimize(
        objective,
        x0=initial_rate,
        args=(spot_price, futures_prices, times),
        method="BFGS"
    )
    
    fitted_rate = result.x[0]
    fitted_prices = spot_price * np.exp(fitted_rate * times)
    residuals = futures_prices - fitted_prices
    residual_pct = (residuals / futures_prices) * 100
    
    r2 = r2_score(futures_prices, fitted_prices)
    rmse = np.sqrt(np.mean(residuals ** 2))
    mape = np.mean(np.abs(residual_pct))
    
    return fitted_rate, r2, rmse, mape, fitted_prices, residuals


def analyze_futures_curve(symbol, parent_symbol, client, target_date, use_front_month_as_spot=True, spot_price=None):
    """Analyze cost-of-carry fit for a futures curve.
    
    Args:
        symbol: Symbol name for display
        parent_symbol: Parent symbol for databento (e.g., "GC.FUT", "CL.FUT", "ZC.FUT")
        client: Databento client
        target_date: Target date for analysis
        use_front_month_as_spot: If True, use front month as spot proxy
        spot_price: If provided and use_front_month_as_spot=False, use this as spot price
        
    Returns:
        dict: Analysis results
    """
    print(f"\n{'='*60}")
    print(f"Analyzing {symbol} Futures")
    print(f"{'='*60}")
    
    # Get futures data
    print(f"Fetching {symbol} futures data...")
    stats, leg_defs = get_all_legs_on(client, target_date, parent=parent_symbol)
    
    # Reset index to make Trade date a column
    stats = stats.reset_index()
    
    # Filter to target date
    stats_target = stats[stats["Trade date"] == target_date].copy()
    stats_target = stats_target.dropna(subset=["Settlement price"])
    
    # Sort by expiration
    stats_target = stats_target.sort_values("expiration")
    
    # Calculate time to expiration in years
    stats_target["time_to_exp"] = (
        (stats_target["expiration"] - pd.Timestamp(target_date).tz_localize("UTC"))
        .dt.total_seconds() / (365.25 * 24 * 3600)
    )
    
    # Filter to contracts with positive time to expiration and going out two years
    stats_target = stats_target[
        (stats_target["time_to_exp"] > 0) & 
        (stats_target["time_to_exp"] <= 2.0)
    ].copy()
    
    if len(stats_target) == 0:
        print(f"⚠ No data found for {symbol} on {target_date}")
        return None
    
    # Get spot price
    if use_front_month_as_spot:
        front_month = stats_target.iloc[0]
        spot = front_month["Settlement price"]
        back_months = stats_target.iloc[1:].copy()
        print(f"\nFront month (spot proxy): {front_month['Symbol']}")
        print(f"Spot price: ${spot:.2f}")
        print(f"Expiration: {front_month['expiration']}")
    else:
        if spot_price is None:
            raise ValueError("spot_price must be provided when use_front_month_as_spot=False")
        spot = spot_price
        back_months = stats_target.copy()
        print(f"\nUsing provided spot price: ${spot:.2f}")
    
    if len(back_months) == 0:
        print(f"⚠ No back months to analyze for {symbol}")
        return None
    
    print(f"\nBack months to analyze: {len(back_months)} contracts")
    print(f"Expiration range: {back_months['expiration'].min()} to {back_months['expiration'].max()}")
    
    # Calculate implied rates
    back_months["implied_rate"] = (
        np.log(back_months["Settlement price"] / spot) / back_months["time_to_exp"]
    )
    back_months["implied_rate_pct"] = back_months["implied_rate"] * 100
    
    # Fit single rate
    fitted_rate, r2, rmse, mape, fitted_prices, residuals = fit_cost_of_carry(
        spot,
        back_months["Settlement price"].values,
        back_months["time_to_exp"].values
    )
    
    # Statistics
    mean_rate = back_months["implied_rate"].mean()
    std_rate = back_months["implied_rate"].std()
    min_rate = back_months["implied_rate"].min()
    max_rate = back_months["implied_rate"].max()
    
    print(f"\nImplied cost-of-carry rates (annualized):")
    print(f"  Mean: {mean_rate*100:.4f}%")
    print(f"  Std Dev: {std_rate*100:.4f}%")
    print(f"  Min: {min_rate*100:.4f}%")
    print(f"  Max: {max_rate*100:.4f}%")
    print(f"  Range: {(max_rate - min_rate)*100:.4f}%")
    
    print(f"\nFitted single cost-of-carry rate: {fitted_rate*100:.4f}%")
    print(f"R-squared: {r2:.4f} ({r2*100:.2f}% of variance explained)")
    print(f"RMSE: ${rmse:.2f}")
    print(f"Mean Absolute Percentage Error: {mape:.4f}%")
    
    return {
        "symbol": symbol,
        "spot_price": spot,
        "fitted_rate": fitted_rate,
        "r2": r2,
        "rmse": rmse,
        "mape": mape,
        "mean_rate": mean_rate,
        "std_rate": std_rate,
        "min_rate": min_rate,
        "max_rate": max_rate,
        "n_contracts": len(back_months),
        "back_months": back_months
    }


def get_crude_spot_price(target_date):
    """Fetch crude oil spot price from EIA website.
    
    Args:
        target_date: Target date (datetime.date)
        
    Returns:
        float: Spot price per barrel, or None if not found
    """
    # EIA URL for WTI crude oil spot prices (Cushing, OK WTI Spot Price FOB)
    url_xls = "https://www.eia.gov/dnav/pet/hist_xls/RWTCD.xls"
    url_html = "https://www.eia.gov/dnav/pet/hist/RWTCD.htm"
    
    try:
        # Method 1: Try HTML table (more reliable)
        print("  Trying HTML table...")
        response = requests.get(url_html, timeout=15)
        if response.status_code == 200:
            try:
                tables = pd.read_html(response.text)
                # EIA tables usually have dates in first column and prices in subsequent columns
                for table in tables:
                    if len(table) > 10:  # Reasonable size table
                        # Look for date-like column
                        for col_idx, col in enumerate(table.columns):
                            # Check if this column contains dates
                            sample_values = table[col].head(10).astype(str)
                            if any('2025' in str(v) or '2024' in str(v) for v in sample_values):
                                # Found date column, price should be in next column
                                if col_idx + 1 < len(table.columns):
                                    price_col = table.columns[col_idx + 1]
                                    # Convert date column to datetime
                                    table['Date'] = pd.to_datetime(table[col], errors='coerce')
                                    table = table.dropna(subset=['Date'])
                                    
                                    # Find closest date
                                    target_ts = pd.Timestamp(target_date)
                                    table['date_diff'] = (table['Date'] - target_ts).abs()
                                    nearest_idx = table['date_diff'].idxmin()
                                    nearest = table.loc[nearest_idx]
                                    
                                    if nearest['date_diff'].days <= 7:
                                        price = pd.to_numeric(nearest[price_col], errors='coerce')
                                        if not pd.isna(price) and price > 0 and price < 200:  # Sanity check
                                            print(f"  ✓ Found spot price: ${price:.2f}")
                                            return float(price)
            except Exception as e:
                print(f"  ⚠ Could not parse HTML table: {e}")
        
        # Method 2: Try Excel file
        if openpyxl is not None:
            print("  Trying Excel file...")
            response = requests.get(url_xls, timeout=15)
            if response.status_code == 200:
                try:
                    df = pd.read_excel(BytesIO(response.content), 
                                     sheet_name='Data 1', 
                                     skiprows=2,
                                     engine='openpyxl')
                    
                    # EIA format: usually first column is date, second is price
                    if len(df.columns) >= 2:
                        date_col = df.columns[0]
                        price_col = df.columns[1]
                        
                        df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
                        df = df.dropna(subset=[date_col])
                        
                        target_ts = pd.Timestamp(target_date)
                        df['date_diff'] = (df[date_col] - target_ts).abs()
                        nearest_idx = df['date_diff'].idxmin()
                        nearest = df.loc[nearest_idx]
                        
                        if nearest['date_diff'].days <= 7:
                            price = pd.to_numeric(nearest[price_col], errors='coerce')
                            if not pd.isna(price) and price > 0 and price < 200:
                                print(f"  ✓ Found spot price: ${price:.2f}")
                                return float(price)
                except Exception as e:
                    print(f"  ⚠ Could not parse Excel file: {e}")
        
        print(f"  ⚠ Could not automatically fetch crude spot price")
        print(f"    Please manually check: {url_html}")
        print(f"    For date: {target_date}")
        print(f"    Or provide the spot price manually in the script")
        return None
        
    except Exception as e:
        print(f"  ⚠ Error fetching crude spot price: {e}")
        print(f"    Please manually check: {url_html}")
        print(f"    For date: {target_date}")
        return None


def print_summary(results, question_num, description):
    """Print summary of analysis results."""
    if results is None:
        return
    
    print(f"\n{'='*60}")
    print(f"QUESTION {question_num}: {description}")
    print(f"{'='*60}")
    
    print(f"\nAnalysis for {results['symbol']} Futures:")
    print(f"  Fitted rate: {results['fitted_rate']*100:.4f}%")
    print(f"  R²: {results['r2']:.4f} ({results['r2']*100:.2f}% variance explained)")
    print(f"  RMSE: ${results['rmse']:.2f}")
    print(f"  MAPE: {results['mape']:.4f}%")
    print(f"  Implied rates: {results['min_rate']*100:.4f}% to {results['max_rate']*100:.4f}%")
    print(f"  Mean implied rate: {results['mean_rate']*100:.4f}% (std: {results['std_rate']*100:.4f}%)")
    
    # Interpretation
    if results['r2'] > 0.99 and results['mape'] < 0.1:
        fit_quality = "excellent"
    elif results['r2'] > 0.95 and results['mape'] < 0.5:
        fit_quality = "good"
    elif results['r2'] > 0.90:
        fit_quality = "moderate"
    else:
        fit_quality = "poor"
    
    print(f"\nConclusion: The model fits {fit_quality}.")
    if results['std_rate'] / abs(results['mean_rate']) < 0.1:
        print(f"  Low variation in implied rates suggests a single rate is reasonable.")
    else:
        print(f"  Moderate variation in implied rates suggests the term structure may not be fully captured by a single rate.")


def main():
    """Main function to run all three analyses."""
    # Configuration
    target_date = datetime.date(2025, 10, 30)
    api_key = 'db-TAJkV7abhtiaPgQqpPYFJL4PfxY9s'
    
    # Manual override for crude spot price if automatic fetch fails
    # Set to None to attempt automatic fetch, or provide a float value
    CRUDE_SPOT_PRICE_MANUAL = None  # e.g., 75.50
    
    # Set up databento client
    client = db.Historical(api_key)
    
    # Question 1: Gold futures
    print("\n" + "="*60)
    print("QUESTION 1: Gold Futures Cost-of-Carry")
    print("="*60)
    gold_results = analyze_futures_curve(
        "Gold",
        "GC.FUT",
        client,
        target_date,
        use_front_month_as_spot=True
    )
    print_summary(gold_results, 1, "How well does a single continuously compounded cost-of-carry rate fit gold futures?")
    
    # Question 2: Crude oil with convenience yield
    print("\n" + "="*60)
    print("QUESTION 2: Crude Oil Cost-of-Carry (with Convenience Yield)")
    print("="*60)
    
    # Get crude spot price
    if CRUDE_SPOT_PRICE_MANUAL is not None:
        crude_spot = CRUDE_SPOT_PRICE_MANUAL
        print(f"Using manually provided crude spot price: ${crude_spot:.2f} per barrel")
    else:
        print("Fetching crude oil spot price from EIA...")
        crude_spot = get_crude_spot_price(target_date)
    
    if crude_spot is not None:
        crude_results = analyze_futures_curve(
            "Crude Oil",
            "CL.FUT",
            client,
            target_date,
            use_front_month_as_spot=False,
            spot_price=crude_spot
        )
        print_summary(crude_results, 2, "How well would a constant rate of convenience-adjusted cost-of-carry fit the crude curve?")
    else:
        print("⚠ Skipping crude analysis - could not fetch spot price")
        print("  To fix this:")
        print("  1. Check https://www.eia.gov/dnav/pet/hist/RWTCD.htm")
        print("  2. Find the WTI spot price for 2025-10-30")
        print("  3. Set CRUDE_SPOT_PRICE_MANUAL in the script to that value")
    
    # Question 3: Corn futures with convenience yield
    print("\n" + "="*60)
    print("QUESTION 3: Corn Futures Cost-of-Carry (with Convenience Yield)")
    print("="*60)
    corn_results = analyze_futures_curve(
        "Corn",
        "ZC.FUT",
        client,
        target_date,
        use_front_month_as_spot=True
    )
    print_summary(corn_results, 3, "How well does a single continuously compounded cost-of-carry minus convenience yield rate fit corn futures?")
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()

