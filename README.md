# Gold Trading Strategy Backtest

## Overview
This project implements a quantitative trading strategy designed to capture micro flash crashes/erroneous trades in the gold market (COMEX/XAUUSD). The strategy places orders around the market price and profits when prices deviate rapidly due to glitches or erroneous trades.

## Strategy Logic

### 1. Order Placement
- Place buy order at (market_price - 10 USD)
- Place sell order at (market_price + 10 USD)  
- Maintain orders within 8-12 USD range from market
- Network delay: 50-500ms for order placement
- Orders are independent (buy/sell don't affect each other)

### 2. Order Execution
- Execute at 100Hz market data (no delay)
- When price hits order price, position is opened
- Only one position at a time (wait for close before new order)

### 3. Position Closure Logic
- Priority 1: Minimum holding time (0.5s) - must wait
- Priority 2: Take profit at 60% of hedge distance (6 USD)
- Priority 3: Max holding time (5s) - force close
- Network delay: 50-500ms for closing orders

### 4. Protection Mechanisms
- Stop if lose 5% of initial capital
- Maximum holding time prevents large losses

### 5. Market Simulation
- 100Hz market data with normal price movements
- 4Hz feed data sent to strategy (simulates real conditions)
- 50 random glitches (1-20 USD) lasting <0.1s each (for full day simulation)
- 10 random glitches for demo (1-hour simulation)

### 6. Performance Metrics
- Total return, win rate, max drawdown
- Sharpe ratio, average holding time
- Order fill rate, commission costs

## Parameters
- **Initial Capital**: $1,000,000
- **Leverage**: 15x
- **Commission**: $0.7 per trade
- **Tick Size**: $0.01
- **Hedge Distance**: ±$10 from market price
- **Range Maintenance**: Keep orders within 8-12 USD of market
- **Stop Loss**: 5% of initial capital
- **Minimum Holding Time**: 0.5 seconds
- **Maximum Holding Time**: 5.0 seconds
- **Take Profit**: $6 (60% of hedge distance)
- **Network Delay**: 50-500ms

## Market Data Simulation
- **Market Frequency**: 100Hz (100 ticks per second)
- **Feed Frequency**: 4Hz (4 ticks per second to strategy)
- **Time Period**: 24 hours (full simulation) / 1 hour (demo)
- **Glitch Frequency**: 50 glitches per day (full) / 10 glitches (demo)
- **Glitch Magnitude**: 1-20 USD randomly
- **Glitch Duration**: <0.1 seconds with quick recovery

## Files
- `gold_strategy_backtest_plot.py` - Main implementation with static plots
- `gold_strategy_results.png` - Generated performance charts

## How to Run
```bash
python gold_strategy_backtest_plot.py
```

## Key Features
- Realistic market simulation with glitches
- Network latency modeling
- Comprehensive performance metrics
- Visual analysis of trading activity
- Risk management controls
- Detailed logging and statistics
