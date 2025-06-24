# -*- coding: utf-8 -*-
import random
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logging
import time
from typing import Tuple
import matplotlib
import matplotlib.dates as mdates
import os

# --- Global Configuration ---
# Matplotlib setup to handle potential font issues
matplotlib.rcParams['axes.unicode_minus'] = False

# Global parameters
START_DATE = "2021-06-01"  # Backtest start date
END_DATE = "2025-02-21"    # Backtest end date
DATA_DIR = "data"          # Directory for CSV data files

# --- Indicator Calculation Functions ---
def compute_returns(data):
    """Calculates daily returns using adjusted close prices."""
    return data['adjClose'].pct_change()

def compute_market_state(nasdaq, vix, sma_short, sma_long, vix_threshold):
    """
    Determines the market state based on NASDAQ index and VIX data.
    - 'bull': Short-term SMA > Long-term SMA and VIX < threshold.
    - 'bear': Short-term SMA < Long-term SMA and VIX > threshold.
    - 'neutral': All other cases.
    """
    nasdaq['SMA_short'] = nasdaq['adjClose'].rolling(window=sma_short, min_periods=1).mean()
    nasdaq['SMA_long'] = nasdaq['adjClose'].rolling(window=sma_long, min_periods=1).mean()
    states = []
    for i in range(len(nasdaq)):
        sma_short_val = nasdaq['SMA_short'].iloc[i]
        sma_long_val = nasdaq['SMA_long'].iloc[i]
        vix_val = vix['adjClose'].iloc[i]
        if sma_short_val > sma_long_val and vix_val < vix_threshold:
            states.append('bull')
        elif sma_short_val < sma_long_val and vix_val > vix_threshold:
            states.append('bear')
        else:
            states.append('neutral')
    return pd.Series(states, index=nasdaq.index)

def compute_rsi(series, period=14):
    """Calculates the Relative Strength Index (RSI)."""
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    roll_up = up.ewm(com=period - 1, adjust=False).mean()
    roll_down = down.ewm(com=period - 1, adjust=False).mean()
    rs = roll_up / roll_down
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi

def compute_atr(data, period=14):
    """Calculates the Average True Range (ATR)."""
    high_low = data['high'] - data['low']
    high_close = abs(data['high'] - data['adjClose'].shift())
    low_close = abs(data['low'] - data['adjClose'].shift())
    tr = high_low.combine(high_close, max).combine(low_close, max)
    atr = tr.ewm(com=period - 1, adjust=False).mean()
    return atr

# --- Data Loading ---
def load_data():
    """
    Loads asset data from local CSVs, aligns dates, and preprocesses it.
    """
    assets = ['JEPQ', 'SVOL', 'TQQQ', 'UVXY', 'SGOL', 'IVV', 'SQQQ']
    data_frames = {}
    
    for asset in assets:
        file_path = os.path.join(DATA_DIR, f"{asset}.csv")
        data_frames[asset] = pd.read_csv(file_path, index_col='date', parse_dates=True)

    # VIX data might have a different filename
    vix_path = os.path.join(DATA_DIR, "VIX_Historical_Data.csv")
    data_frames['VIX'] = pd.read_csv(vix_path, index_col='date', parse_dates=True)

    # Find common date index across all data
    common_dates = None
    for df in data_frames.values():
        if common_dates is None:
            common_dates = df.index
        else:
            common_dates = common_dates.intersection(df.index)
            
    common_dates = common_dates[(common_dates >= START_DATE) & (common_dates <= END_DATE)]

    # Align all DataFrames to the common dates
    aligned_dfs = {}
    for name, df in data_frames.items():
        aligned_df = df.loc[common_dates].copy()
        aligned_df.fillna(method='ffill', inplace=True)
        aligned_dfs[name] = aligned_df
        
    return aligned_dfs['JEPQ'], aligned_dfs['SVOL'], aligned_dfs['TQQQ'], aligned_dfs['UVXY'], aligned_dfs['SGOL'], aligned_dfs['IVV'], aligned_dfs['VIX'], aligned_dfs['SQQQ']

# --- Strategy Engine ---
class StrategyEngine:
    """Core module for backtesting and trading logic."""
    def run_backtest(self, jepq, svol, tqqq, uvxy, sgol, nasdaq, vix, sqqq,
                       atr_period=14, sma_short=19, sma_long=38, vix_threshold=27, rsi_period=17):
        """Runs the backtest and returns a portfolio DataFrame with results."""
        if sma_short >= sma_long:
            sma_long = sma_short + 1 # Ensure long period is greater than short period

        portfolio = pd.DataFrame(index=nasdaq.index)
        
        # --- Pre-compute all indicators ---
        portfolio['Market_State'] = compute_market_state(nasdaq, vix, sma_short, sma_long, vix_threshold)
        portfolio['Nasdaq_Momentum'] = nasdaq['adjClose'].pct_change(20)
        portfolio['VIX_Level'] = vix['adjClose']
        portfolio['TQQQ_RSI'] = compute_rsi(tqqq['adjClose'], period=rsi_period)
        portfolio['SQQQ_RSI'] = compute_rsi(sqqq['adjClose'], period=rsi_period)
        
        asset_data = {'jepq': jepq, 'svol': svol, 'tqqq': tqqq, 'uvxy': uvxy, 'sgol': sgol, 'sqqq': sqqq}
        asset_atrs = {name: compute_atr(df, period=atr_period) for name, df in asset_data.items()}

        # Initialize portfolio columns
        portfolio['Total_return'] = 0.0
        portfolio['Cumulative_return'] = 1.0
        weights_cols = [f'{name.upper()}_weight' for name in asset_data.keys()]
        for col in weights_cols:
            portfolio[col] = 0.0
        
        old_weights = {name: 0.0 for name in asset_data.keys()}

        # --- Main Backtest Loop ---
        for i in range(1, len(portfolio)):
            idx = portfolio.index[i]
            prev_idx = portfolio.index[i-1]
            
            state = portfolio.at[idx, 'Market_State']
            momentum = portfolio.at[idx, 'Nasdaq_Momentum']
            vix_today = portfolio.at[idx, 'VIX_Level']
            rsi_tqqq = portfolio.at[idx, 'TQQQ_RSI']
            
            # 1. Determine target weights based on market state
            target_weights = {name: 0.0 for name in asset_data.keys()}
            if state == 'bull':
                if (momentum > 0.04) and (vix_today < 22):
                    target_weights['tqqq'] = 0.9
                    target_weights['sgol'] = 0.1
                else:
                    target_weights['tqqq'] = 0.1
                    target_weights['sgol'] = 0.4
                    target_weights['jepq'] = 0.5
            elif state == 'bear':
                target_weights['uvxy'] = 1.0 if vix_today > 30 else 0.0
            else:  # neutral
                if rsi_tqqq < 20:
                    target_weights['tqqq'] = 0.6; target_weights['svol'] = 0.1; target_weights['sgol'] = 0.3
                elif rsi_tqqq > 80:
                    target_weights['sqqq'] = 0.6; target_weights['svol'] = 0.1; target_weights['sgol'] = 0.3
                else:
                    target_weights['tqqq'] = 0.1; target_weights['svol'] = 0.1; target_weights['sgol'] = 0.8
            
            # 2. Gradual position adjustment
            n_days = 5 if state == 'bull' else (1 if state == 'bear' else 2)
            final_weights = {}
            for asset in old_weights:
                final_weights[asset] = ((n_days - 1) * old_weights[asset] + target_weights[asset]) / n_days
            
            # 3. ATR stop-loss check
            atr_multiplier = 1.1
            for name, df in asset_data.items():
                if final_weights[name] > 0 and df['adjClose'].at[idx] < (df['adjClose'].at[prev_idx] - atr_multiplier * asset_atrs[name].at[prev_idx]):
                    final_weights[name] = 0.0

            # 4. Calculate daily return and update portfolio
            daily_ret = 0.0
            for name, df in asset_data.items():
                pct_change = df['adjClose'].pct_change().at[idx]
                daily_ret += final_weights[name] * (pct_change if pd.notna(pct_change) else 0)
            
            portfolio.at[idx, 'Total_return'] = daily_ret
            portfolio.at[idx, 'Cumulative_return'] = portfolio['Cumulative_return'].at[prev_idx] * (1 + daily_ret)
            
            # Store final weights and update for next iteration
            for name in asset_data.keys():
                portfolio.at[idx, f'{name.upper()}_weight'] = final_weights[name]
            old_weights = final_weights

        return portfolio

# --- Performance Metrics ---
def compute_metrics(portfolio, state=None):
    """Calculates and prints key performance indicators."""
    sub_portfolio = portfolio if state is None else portfolio[portfolio['Market_State'] == state]
    state_name = "Overall" if state is None else state.upper()
    
    if sub_portfolio.empty:
        print(f"⚠️ No data for {state_name} state.")
        return
    
    returns = sub_portfolio['Total_return'].dropna()
    if len(returns) < 2:
        print(f"ℹ️ Not enough data for {state_name} to compute metrics.")
        return

    annual_return = returns.mean() * 252
    annual_volatility = returns.std() * np.sqrt(252)
    sharpe_ratio = annual_return / annual_volatility if annual_volatility > 0 else 0
    
    cumulative_return = sub_portfolio['Cumulative_return']
    peak = cumulative_return.cummax()
    drawdown = (cumulative_return - peak) / peak
    max_drawdown = drawdown.min()
    
    final_value = cumulative_return.iloc[-1]
    
    print(f"📊 **{state_name} Performance**")
    print(f"   - Annual Return: {annual_return:.2%}")
    print(f"   - Annual Volatility: {annual_volatility:.2%}")
    print(f"   - Sharpe Ratio: {sharpe_ratio:.2f}")
    print(f"   - Max Drawdown: {max_drawdown:.2%}")
    print(f"   - Final NAV: {final_value:.2f}")
    print("-" * 50)

def plot_equity_curve(portfolio):
    """Plots and saves the equity curve chart."""
    plt.figure(figsize=(14, 7))
    plt.plot(portfolio.index, portfolio['Cumulative_return'], label='Strategy Cumulative Return', color='royalblue')
    plt.title('Equity Curve', fontsize=16)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Cumulative Return (Log Scale)', fontsize=12)
    plt.yscale('log')
    plt.legend()
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.gca().yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: '{:.2f}'.format(y)))
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig('equity_curve.png', dpi=300)
    print("✅ Equity curve chart saved as 'equity_curve.png'")
    plt.show()

# --- Genetic Algorithm Optimization ---
def fitness_function(params, data_dict):
    """Fitness function for the Genetic Algorithm to evaluate parameter sets."""
    sma_short, sma_long, vix_threshold, atr_period, rsi_period = map(int, params)
    
    if sma_short >= sma_long: return -999 # Penalize invalid parameter combinations

    strategy = StrategyEngine()
    portfolio = strategy.run_backtest(**data_dict, atr_period=atr_period, sma_short=sma_short,
                                      sma_long=sma_long, vix_threshold=vix_threshold, rsi_period=rsi_period)
    
    returns = portfolio['Total_return'].dropna()
    if returns.std() == 0: return 0 # Avoid division by zero
        
    annual_return = returns.mean() * 252
    annual_volatility = returns.std() * np.sqrt(252)
    sharpe_ratio = annual_return / annual_volatility
    
    peak = portfolio['Cumulative_return'].cummax()
    max_drawdown = abs(((portfolio['Cumulative_return'] - peak) / peak).min()) # Use absolute value
    
    # Objective: High Sharpe, High Return, Low Drawdown
    fitness = sharpe_ratio + (annual_return * 0.5) - (max_drawdown * 1.5)
    return fitness

def genetic_algorithm(data_dict, pop_size=20, generations=10, mutation_rate=0.1):
    """Executes the Genetic Algorithm to find optimal strategy parameters."""
    param_bounds = [(5, 25), (26, 60), (15, 35), (10, 20), (10, 20)]

    population = [[random.randint(b[0], b[1]) for b in param_bounds] for _ in range(pop_size)]
    
    best_fitness_so_far = -float('inf')
    
    for generation in range(generations):
        fitness_scores = [fitness_function(ind, data_dict) for ind in population]
        
        # Elite Selection + Tournament Selection
        sorted_indices = np.argsort(fitness_scores)[::-1]
        selected_population = [population[i] for i in sorted_indices[:pop_size//2]]
        
        # Crossover
        new_population = selected_population[:]
        while len(new_population) < pop_size:
            p1, p2 = random.sample(selected_population, 2)
            crossover_point = random.randint(1, len(p1) - 1)
            child = p1[:crossover_point] + parent2[crossover_point:]
            
            # Mutation
            if random.random() < mutation_rate:
                mutation_point = random.randint(0, len(child) - 1)
                bounds = param_bounds[mutation_point]
                child[mutation_point] = random.randint(bounds[0], bounds[1])
            new_population.append(child)

        population = new_population
        current_best_fitness = max(fitness_scores)
        if current_best_fitness > best_fitness_so_far:
            best_fitness_so_far = current_best_fitness
        print(f"Generation {generation+1}/{generations} - Best Fitness: {best_fitness_so_far:.4f}")

    final_fitness_scores = [fitness_function(ind, data_dict) for ind in population]
    best_individual = population[np.argmax(final_fitness_scores)]
    return list(map(int, best_individual))

# --- Main Execution Flow ---
def main():
    """Main function to run the entire process."""
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    try:
        jepq, svol, tqqq, uvxy, sgol, nasdaq, vix, sqqq = load_data()
        data_dict = {'jepq': jepq, 'svol': svol, 'tqqq': tqqq, 'uvxy': uvxy, 'sgol': sgol, 
                     'nasdaq': nasdaq, 'vix': vix, 'sqqq': sqqq}
        logging.info("✅ Data loaded successfully.")
    except FileNotFoundError as e:
        logging.error(f"❌ Data loading failed. Ensure CSV files are in the '{DATA_DIR}' directory. Error: {e}")
        return

    # 2. Run Genetic Algorithm to find optimal parameters
    logging.info("🔬 Starting Genetic Algorithm to find optimal parameters...")
    best_params = genetic_algorithm(data_dict, pop_size=20, generations=10, mutation_rate=0.1)
    print("\n" + "="*50)
    print(f"🏆 Optimal Parameters Found: {best_params}")
    print("="*50 + "\n")
    sma_short, sma_long, vix_threshold, atr_period, rsi_period = best_params

    # 3. Run final backtest with the best parameters
    logging.info("🚀 Running final backtest with optimal parameters...")
    strategy = StrategyEngine()
    portfolio = strategy.run_backtest(**data_dict, atr_period=atr_period, sma_short=sma_short,
                                      sma_long=sma_long, vix_threshold=vix_threshold, rsi_period=rsi_period)
    logging.info("✅ Final backtest complete.")

    # 4. Print performance report
    print("\n" + "#"*50)
    print("### Final Backtest Performance Report ###")
    print("#"*50 + "\n")
    compute_metrics(portfolio)
    for ms in ["bull", "bear", "neutral"]:
        compute_metrics(portfolio, state=ms)

    # 5. Plot and save the equity curve
    logging.info("🎨 Plotting and saving equity curve...")
    plot_equity_curve(portfolio)

if __name__ == "__main__":
    main()
