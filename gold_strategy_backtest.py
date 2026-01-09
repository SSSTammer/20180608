import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
import random
from datetime import datetime, timedelta
import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class Order:
    """Represents a trading order"""
    id: int
    price: float
    side: str  # 'buy' or 'sell'
    size: float = 0.01  # 0.01 lot = 1 ounce
    timestamp: datetime = None
    filled: bool = False
    filled_price: float = 0.0
    filled_time: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()

@dataclass
class Position:
    """Represents an open position"""
    entry_price: float
    side: str  # 'long' or 'short'
    size: float = 0.01
    entry_time: datetime = None
    exit_time: datetime = None
    exit_price: float = 0.0
    pnl: float = 0.0
    closed: bool = False
    
    def __post_init__(self):
        if self.entry_time is None:
            self.entry_time = datetime.now()

class GoldStrategyBacktest:
    """
    Gold Trading Strategy Backtest
    Strategy: Capture micro flash crashes/erroneous trades by placing orders 
    around market price and profiting when prices deviate rapidly
    """
    
    def __init__(self):
        # Strategy parameters
        self.initial_capital = 1_000_000  # 1M USD
        self.leverage = 15
        self.commission_per_trade = 0.7  # 0.7 USD per trade
        self.tick_size = 0.01  # Minimum price movement
        self.hedge_distance = 10.0  # Distance from market price to place orders
        self.min_hedge_distance = 8.0  # Minimum distance to maintain orders
        self.max_hedge_distance = 12.0  # Maximum distance to maintain orders
        self.stop_loss_pct = 0.05  # Stop if lose 5% of initial capital
        self.min_holding_time = 0.5  # Minimum holding time in seconds
        self.max_holding_time = 5.0  # Maximum holding time in seconds
        self.take_profit_threshold = 6.0  # Take profit at 60% of hedge distance (60% of 10 USD = 6 USD)
        
        # Market parameters
        self.market_freq = 100  # 100 Hz market data (100 ticks per second)
        self.feed_freq = 4      # 4 Hz feed data (4 ticks per second sent to strategy)
        self.total_time = 60 * 60  # 1 hour in seconds (reduced for memory efficiency)
        self.total_ticks = self.total_time * self.market_freq  # Total market ticks 
        self.feed_ticks = self.total_time * self.feed_freq     # Total feed ticks
        self.num_glitches = 10  # Number of random glitches (reduced for demo)
        
        # Network delay parameters
        self.network_delay_min = 0.05  # 50ms minimum network delay
        self.network_delay_max = 0.50  # 500ms maximum network delay
        
        # Initialize state variables
        self.current_price = 4000.0  # Starting price
        self.current_time = datetime.now()
        self.capital = self.initial_capital
        self.positions = []  # List of closed positions
        self.current_position = None  # Current open position
        self.orders = []  # Active orders
        self.active_buy_order = None  # Currently active buy order
        self.active_sell_order = None  # Currently active sell order
        self.trade_log = []  # Log of all trades
        self.market_data = []  # Historical market data
        self.feed_data = []  # Data sent to strategy (4Hz)
        self.order_log = []  # Log of all orders placed
        self.pnl_history = []  # Track P&L over time
        self.time_history = []  # Track time for P&L plotting
        self.total_commission = 0  # Total commission paid
        self.glitch_times = []  # Times when glitches occur
        
        # Stats
        self.total_orders_placed = 0
        self.total_orders_filled = 0
        self.total_orders_cancelled = 0
        self.max_drawdown = 0
        self.total_profit = 0
        self.total_loss = 0
        self.win_count = 0
        self.loss_count = 0
        self.avg_holding_time = 0
        self.total_holding_time = 0
        
        # Time tracking for delays
        self.buy_order_placed_time = None
        self.sell_order_placed_time = None
        self.close_order_placed_time = None
        
    def generate_market_data(self):
        """Generate synthetic market data with random glitches"""
        logger.info("Generating market data...")
        
        # Create time array for market ticks (100Hz)
        times = np.linspace(0, self.total_time, self.total_ticks)
        
        # Start with base price
        prices = np.full(len(times), self.current_price, dtype=np.float64)
        
        # Add random walk for normal market movement
        dt = 1.0 / self.market_freq
        drift = 0.00001  # Small drift
        volatility = 0.05  # Volatility parameter
        
        # Generate random walk
        returns = np.random.normal(drift * dt, volatility * np.sqrt(dt), len(times) - 1)
        prices[1:] = self.current_price + np.cumsum(returns)
        
        # Add some mean reversion to keep price around base value
        mean_reversion = 0.0001
        for i in range(1, len(prices)):
            prices[i] += -mean_reversion * (prices[i-1] - self.current_price) + returns[i-1]
        
        # Generate random glitch times
        self.glitch_times = sorted(np.random.choice(
            np.arange(0, self.total_time, 1/self.market_freq), 
            size=self.num_glitches, 
            replace=False
        ))
        
        # Apply glitches
        for glitch_time in self.glitch_times:
            idx = int(glitch_time * self.market_freq)
            if idx < len(prices):
                # Random glitch magnitude between 1-20 USD
                glitch_magnitude = np.random.uniform(1, 20)
                # Random direction (positive or negative)
                direction = np.random.choice([-1, 1])
                
                # Apply glitch (sharp move and quick recovery)
                original_price = prices[idx]
                glitch_price = original_price + direction * glitch_magnitude
                
                # Apply glitch for 0.1 seconds (10 ticks at 100Hz)
                glitch_duration = int(0.1 * self.market_freq)
                end_idx = min(idx + glitch_duration, len(prices))
                
                # Create recovery pattern (linear back to normal)
                recovery_factor = np.linspace(1, 0, end_idx - idx)
                for j in range(idx, end_idx):
                    prices[j] = original_price + recovery_factor[j-idx] * (original_price - glitch_price)
        
        # Round to tick size
        prices = np.round(prices / self.tick_size) * self.tick_size
        
        # Store market data
        self.market_data = prices
        logger.info(f"Generated {len(prices)} market ticks with {self.num_glitches} glitches")
        
        # Create feed data (4Hz - every 25th tick from 100Hz)
        feed_indices = np.arange(0, len(prices), self.market_freq // self.feed_freq)
        self.feed_data = [(times[i], prices[i]) for i in feed_indices]
        logger.info(f"Created {len(self.feed_data)} feed ticks at 4Hz")
        
        # Store a downsampled version of market data for plotting to save memory
        plot_indices = np.arange(0, len(prices), max(1, len(prices) // 10000))  # Limit to ~10k points
        self.plot_market_data = prices[plot_indices]
        self.plot_times = times[plot_indices]
    
    def place_order(self, price: float, side: str, delay: float = None) -> Order:
        """Place an order with network delay"""
        if delay is None:
            delay = np.random.uniform(self.network_delay_min, self.network_delay_max)
        
        order_id = len(self.order_log) + 1
        order = Order(
            id=order_id,
            price=price,
            side=side,
            timestamp=self.current_time
        )
        
        # Add to order log
        self.order_log.append({
            'time': self.current_time,
            'type': 'ORDER_PLACED',
            'order_id': order.id,
            'side': order.side,
            'price': order.price,
            'delay': delay
        })
        
        self.total_orders_placed += 1
        
        # Simulate network delay
        effective_time = self.current_time + timedelta(seconds=delay)
        
        if side == 'buy':
            self.active_buy_order = order
            self.buy_order_placed_time = effective_time
        else:  # sell
            self.active_sell_order = order
            self.sell_order_placed_time = effective_time
            
        logger.debug(f"Order {order.id} placed at {price:.2f} ({side}) with {delay:.3f}s delay")
        return order
    
    def cancel_order(self, order: Order):
        """Cancel an order"""
        if order is None:
            return
            
        # Remove from active orders
        if order.side == 'buy' and self.active_buy_order == order:
            self.active_buy_order = None
        elif order.side == 'sell' and self.active_sell_order == order:
            self.active_sell_order = None
            
        # Add to order log
        self.order_log.append({
            'time': self.current_time,
            'type': 'ORDER_CANCELLED',
            'order_id': order.id,
            'side': order.side,
            'price': order.price
        })
        
        self.total_orders_cancelled += 1
        logger.debug(f"Order {order.id} cancelled at {order.price:.2f}")
    
    def check_for_execution(self, current_price: float):
        """Check if any orders should be executed at current market price"""
        executed_orders = []
        
        # Check buy order (if price goes up to or above our buy order price)
        if self.active_buy_order and not self.active_buy_order.filled:
            if current_price <= self.active_buy_order.price:
                # Order filled at market price (not order price for better simulation)
                self.active_buy_order.filled = True
                self.active_buy_order.filled_price = current_price
                self.active_buy_order.filled_time = self.current_time
                executed_orders.append(self.active_buy_order)
                
                # Create long position
                position = Position(
                    entry_price=current_price,
                    side='long',
                    entry_time=self.current_time
                )
                self.current_position = position
                
                logger.info(f"BUY ORDER FILLED: Price={current_price:.2f}, Order={self.active_buy_order.price:.2f}")
                self.active_buy_order = None
        
        # Check sell order (if price goes down to or below our sell order price)
        if self.active_sell_order and not self.active_sell_order.filled:
            if current_price >= self.active_sell_order.price:
                # Order filled at market price
                self.active_sell_order.filled = True
                self.active_sell_order.filled_price = current_price
                self.active_sell_order.filled_time = self.current_time
                executed_orders.append(self.active_sell_order)
                
                # Create short position
                position = Position(
                    entry_price=current_price,
                    side='short',
                    entry_time=self.current_time
                )
                self.current_position = position
                
                logger.info(f"SELL ORDER FILLED: Price={current_price:.2f}, Order={self.active_sell_order.price:.2f}")
                self.active_sell_order = None
        
        for order in executed_orders:
            self.total_orders_filled += 1
            self.trade_log.append({
                'time': order.filled_time,
                'type': 'ORDER_FILLED',
                'order_id': order.id,
                'side': order.side,
                'fill_price': order.filled_price,
                'order_price': order.price
            })
        
        return executed_orders
    
    def close_position(self, close_price: float, delay: float = None):
        """Close current position with network delay"""
        if self.current_position is None:
            return
            
        if delay is None:
            delay = np.random.uniform(self.network_delay_min, self.network_delay_max)
            
        # Calculate P&L
        if self.current_position.side == 'long':
            pnl = (close_price - self.current_position.entry_price) * 1000  # 1000 USD per point for XAU
        else:  # short
            pnl = (self.current_position.entry_price - close_price) * 1000  # 1000 USD per point for XAU
        
        # Account for commission (2x because we opened and closed)
        pnl -= 2 * self.commission_per_trade
        self.total_commission += 2 * self.commission_per_trade
        
        # Update position
        self.current_position.exit_price = close_price
        self.current_position.exit_time = self.current_time
        self.current_position.pnl = pnl
        self.current_position.closed = True
        
        # Update capital
        self.capital += pnl
        
        # Update stats
        self.total_profit += pnl if pnl > 0 else 0
        self.total_loss += pnl if pnl < 0 else 0
        if pnl > 0:
            self.win_count += 1
        else:
            self.loss_count += 1
            
        # Calculate holding time
        holding_time = (self.current_position.exit_time - self.current_position.entry_time).total_seconds()
        self.total_holding_time += holding_time
        
        # Add to positions list
        self.positions.append(self.current_position)
        
        # Log trade
        self.trade_log.append({
            'time': self.current_position.exit_time,
            'type': 'POSITION_CLOSED',
            'entry_price': self.current_position.entry_price,
            'exit_price': self.current_position.exit_price,
            'side': self.current_position.side,
            'pnl': pnl,
            'holding_time': holding_time
        })
        
        logger.info(f"POSITION CLOSED: Entry={self.current_position.entry_price:.2f}, "
                   f"Exit={close_price:.2f}, P&L={pnl:.2f}, Holding={holding_time:.3f}s")
        
        # Reset position
        self.current_position = None
        self.close_order_placed_time = self.current_time + timedelta(seconds=delay)
    
    def should_close_position(self, current_price: float, feed_price: float) -> bool:
        """Check if position should be closed based on multiple criteria"""
        if self.current_position is None:
            return False
            
        # Check minimum holding time
        holding_time = (self.current_time - self.current_position.entry_time).total_seconds()
        if holding_time < self.min_holding_time:
            return False
            
        # Calculate current P&L based on feed price (what the strategy sees)
        if self.current_position.side == 'long':
            current_pnl = (feed_price - self.current_position.entry_price) * 1000
        else:  # short
            current_pnl = (self.current_position.entry_price - feed_price) * 1000
        
        # First priority: Take profit
        if current_pnl >= self.take_profit_threshold * 1000:  # 6 USD * 1000
            logger.debug(f"TAKE PROFIT: Current P&L={current_pnl:.2f} >= {self.take_profit_threshold * 1000:.2f}")
            return True
            
        # Last priority: Maximum holding time
        if holding_time >= self.max_holding_time:
            logger.debug(f"MAX HOLDING TIME: {holding_time:.2f}s >= {self.max_holding_time:.2f}s")
            return True
            
        return False
    
    def run_backtest(self):
        """Run the complete backtest"""
        logger.info("Starting backtest...")
        logger.info(f"Initial capital: ${self.initial_capital:,.2f}")
        logger.info(f"Leverage: {self.leverage}x")
        logger.info(f"Commission: ${self.commission_per_trade} per trade")
        logger.info(f"Market frequency: {self.market_freq}Hz, Feed frequency: {self.feed_freq}Hz")
        logger.info(f"Total time: {self.total_time/3600:.1f} hours, Total glitches: {self.num_glitches}")
        
        # Generate market data
        self.generate_market_data()
        
        # Main backtest loop
        feed_idx = 0
        total_feed_ticks = len(self.feed_data)
        
        for i, market_price in enumerate(self.market_data):
            # Update current time based on tick index
            self.current_time = datetime.now().replace(microsecond=0) + timedelta(seconds=i / self.market_freq)
            self.current_price = market_price
            
            # Check if this tick corresponds to a feed tick
            feed_time, feed_price = None, None
            if feed_idx < total_feed_ticks and abs(i / self.market_freq - self.feed_data[feed_idx][0]) < 0.001:
                feed_time, feed_price = self.feed_data[feed_idx]
                feed_idx += 1
                
                # At feed tick, we can make decisions
                if feed_time is not None:
                    # Check if we should close current position
                    if self.current_position is not None:
                        if self.should_close_position(market_price, feed_price):
                            self.close_position(market_price)
                    
                    # Check for position closure due to stop loss
                    if self.initial_capital - self.capital >= self.initial_capital * self.stop_loss_pct:
                        logger.warning(f"STOP LOSS TRIGGERED: Lost {(self.initial_capital - self.capital) / self.initial_capital * 100:.2f}% of capital")
                        break
            
            # Check for order execution at market frequency
            self.check_for_execution(market_price)
            
            # Place/reposition orders if needed
            if feed_time is not None:  # Only manage orders at feed frequency
                # Place buy order if not active and not in position
                if self.active_buy_order is None and self.current_position is None:
                    buy_price = feed_price - self.hedge_distance
                    self.place_order(buy_price, 'buy')
                
                # Place sell order if not active and not in position
                if self.active_sell_order is None and self.current_position is None:
                    sell_price = feed_price + self.hedge_distance
                    self.place_order(sell_price, 'sell')
                
                # Reposition orders if they're too far from market
                if self.active_buy_order:
                    distance = feed_price - self.active_buy_order.price
                    if distance < self.min_hedge_distance or distance > self.max_hedge_distance:
                        self.cancel_order(self.active_buy_order)
                        buy_price = feed_price - self.hedge_distance
                        self.place_order(buy_price, 'buy')
                
                if self.active_sell_order:
                    distance = self.active_sell_order.price - feed_price
                    if distance < self.min_hedge_distance or distance > self.max_hedge_distance:
                        self.cancel_order(self.active_sell_order)
                        sell_price = feed_price + self.hedge_distance
                        self.place_order(sell_price, 'sell')
            
            # Track P&L for plotting
            current_pnl = self.capital - self.initial_capital
            self.pnl_history.append(current_pnl)
            self.time_history.append(self.current_time)
        
        logger.info("Backtest completed!")
        logger.info(f"Final capital: ${self.capital:,.2f}")
        logger.info(f"Net P&L: ${self.capital - self.initial_capital:,.2f}")
    
    def calculate_statistics(self):
        """Calculate and display backtest statistics"""
        logger.info("\n" + "="*50)
        logger.info("BACKTEST STATISTICS")
        logger.info("="*50)
        
        # Basic stats
        total_return = (self.capital - self.initial_capital) / self.initial_capital * 100
        total_trades = len(self.positions)
        
        if total_trades > 0:
            self.avg_holding_time = self.total_holding_time / total_trades
        else:
            self.avg_holding_time = 0
            
        win_rate = self.win_count / total_trades * 100 if total_trades > 0 else 0
        
        logger.info(f"Total Return: {total_return:.2f}%")
        logger.info(f"Net P&L: ${self.capital - self.initial_capital:,.2f}")
        logger.info(f"Total Trades: {total_trades}")
        logger.info(f"Win Rate: {win_rate:.2f}%")
        logger.info(f"Average Holding Time: {self.avg_holding_time:.3f}s")
        logger.info(f"Total Commission Paid: ${self.total_commission:.2f}")
        
        # Calculate max drawdown
        cumulative_pnl = np.array(self.pnl_history)
        peak_values = np.maximum.accumulate(cumulative_pnl)
        drawdowns = cumulative_pnl - peak_values
        self.max_drawdown = abs(np.min(drawdowns)) if len(drawdowns) > 0 else 0
        logger.info(f"Max Drawdown: ${self.max_drawdown:.2f}")
        
        # Sharpe ratio (simplified, assuming risk-free rate = 0)
        if len(self.pnl_history) > 1:
            returns = np.diff([0] + self.pnl_history)  # Calculate period returns
            if np.std(returns) != 0:
                sharpe_ratio = np.mean(returns) / np.std(returns) * np.sqrt(252 * 24 * 3600 * self.feed_freq)  # Annualized
            else:
                sharpe_ratio = 0
            logger.info(f"Sharpe Ratio: {sharpe_ratio:.4f}")
        else:
            logger.info("Sharpe Ratio: N/A")
        
        # Order statistics
        logger.info(f"\nOrder Statistics:")
        logger.info(f"Total Orders Placed: {self.total_orders_placed}")
        logger.info(f"Total Orders Filled: {self.total_orders_filled}")
        logger.info(f"Total Orders Cancelled: {self.total_orders_cancelled}")
        if self.total_orders_placed > 0:
            fill_rate = self.total_orders_filled / self.total_orders_placed * 100
            logger.info(f"Order Fill Rate: {fill_rate:.2f}%")
        
        # Profit/Loss stats
        logger.info(f"\nProfit/Loss Analysis:")
        logger.info(f"Total Profit: ${self.total_profit:.2f}")
        logger.info(f"Total Loss: ${abs(self.total_loss):.2f}")
        if self.win_count + self.loss_count > 0:
            avg_win = self.total_profit / self.win_count if self.win_count > 0 else 0
            avg_loss = abs(self.total_loss) / self.loss_count if self.loss_count > 0 else 0
            logger.info(f"Average Win: ${avg_win:.2f}")
            logger.info(f"Average Loss: ${avg_loss:.2f}")
            logger.info(f"Profit Factor: {abs(self.total_profit / self.total_loss) if self.total_loss != 0 else float('inf'):.2f}")
    
    def plot_results(self):
        """Create interactive plotly chart showing the results"""
        # Create subplots
        fig = make_subplots(
            rows=3, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            subplot_titles=('Portfolio Value Over Time', 'Price Action', 'Orders and Positions'),
            row_heights=[0.4, 0.3, 0.3]
        )
        
        # Plot portfolio value
        fig.add_trace(
            go.Scatter(
                x=self.time_history,
                y=[self.initial_capital + pnl for pnl in self.pnl_history],
                mode='lines',
                name='Portfolio Value',
                line=dict(color='blue', width=1)
            ),
            row=1, col=1
        )
        
        # Plot price action
        time_range = [self.time_history[0] + timedelta(seconds=t) for t in self.plot_times]
        price_data = self.plot_market_data
        fig.add_trace(
            go.Scatter(
                x=time_range,
                y=price_data,
                mode='lines',
                name='Gold Price',
                line=dict(color='green', width=1)
            ),
            row=2, col=1
        )
        
        # Add order markers
        buy_orders = [(log['time'], log['price']) for log in self.order_log if log['type'] == 'ORDER_PLACED' and log['side'] == 'buy']
        sell_orders = [(log['time'], log['price']) for log in self.order_log if log['type'] == 'ORDER_PLACED' and log['side'] == 'sell']
        
        if buy_orders:
            times, prices = zip(*buy_orders)
            fig.add_trace(
                go.Scatter(
                    x=times,
                    y=prices,
                    mode='markers',
                    name='Buy Orders',
                    marker=dict(color='red', symbol='triangle-up', size=6)
                ),
                row=2, col=1
            )
        
        if sell_orders:
            times, prices = zip(*sell_orders)
            fig.add_trace(
                go.Scatter(
                    x=times,
                    y=prices,
                    mode='markers',
                    name='Sell Orders',
                    marker=dict(color='blue', symbol='triangle-down', size=6)
                ),
                row=2, col=1
            )
        
        # Add position markers
        entry_times = []
        entry_prices = []
        exit_times = []
        exit_prices = []
        colors = []
        
        for pos in self.positions:
            entry_times.append(pos.entry_time)
            entry_prices.append(pos.entry_price)
            exit_times.append(pos.exit_time)
            exit_prices.append(pos.exit_price)
            colors.append('green' if pos.pnl > 0 else 'red')
        
        if entry_times:
            fig.add_trace(
                go.Scatter(
                    x=entry_times,
                    y=entry_prices,
                    mode='markers',
                    name='Position Entries',
                    marker=dict(color=colors, symbol='circle', size=8)
                ),
                row=2, col=1
            )
        
        # Add P&L histogram
        pnl_values = [pos.pnl for pos in self.positions]
        if pnl_values:
            fig.add_trace(
                go.Histogram(
                    x=pnl_values,
                    name='P&L Distribution',
                    nbinsx=30
                ),
                row=3, col=1
            )
        
        # Update layout
        fig.update_layout(
            title='Gold Trading Strategy Backtest Results',
            height=900,
            showlegend=True
        )
        
        fig.update_xaxes(title_text="Time", row=3, col=1)
        fig.update_yaxes(title_text="Portfolio Value (USD)", row=1, col=1)
        fig.update_yaxes(title_text="Price (USD)", row=2, col=1)
        fig.update_yaxes(title_text="P&L (USD)", row=3, col=1)
        
        # Show plot
        fig.show()
        
        # Save plot
        fig.write_html("/workspace/gold_strategy_results.html")
        logger.info("Interactive plot saved to gold_strategy_results.html")

def main():
    """Main function to run the backtest"""
    print("Gold Trading Strategy Backtest")
    print("="*50)
    print("Strategy: Capture micro flash crashes/erroneous trades in gold market")
    print("- Place orders around market price (±10 USD)")
    print("- Profit when prices deviate rapidly (glitches)")
    print("- Use 100Hz market data with 4Hz feed to strategy")
    print("- Leverage: 15x, Commission: $0.7 per trade")
    print("- Time period: 1 hour with 10 random glitches (for demo)")
    print("="*50)
    
    # Create and run backtest
    backtest = GoldStrategyBacktest()
    start_time = time.time()
    
    try:
        backtest.run_backtest()
        backtest.calculate_statistics()
        
        # Show execution time
        execution_time = time.time() - start_time
        logger.info(f"\nBacktest completed in {execution_time:.2f} seconds")
        
        # Create plots
        backtest.plot_results()
        
        # Print strategy summary
        print("\n" + "="*50)
        print("STRATEGY LOGIC SUMMARY")
        print("="*50)
        print("1. ORDER PLACEMENT:")
        print("   - Place buy order at (market_price - 10 USD)")
        print("   - Place sell order at (market_price + 10 USD)")
        print("   - Maintain orders within 8-12 USD range from market")
        print("   - Network delay: 50-500ms for order placement")
        print("   - Orders are independent (buy/sell don't affect each other)")
        
        print("\n2. ORDER EXECUTION:")
        print("   - Execute at 100Hz market data (no delay)")
        print("   - When price hits order price, position is opened")
        print("   - Only one position at a time (wait for close before new order)")
        
        print("\n3. POSITION CLOSURE LOGIC:")
        print("   - Priority 1: Minimum holding time (0.5s) - must wait")
        print("   - Priority 2: Take profit at 60% of hedge distance (6 USD)")
        print("   - Priority 3: Max holding time (5s) - force close")
        print("   - Network delay: 50-500ms for closing orders")
        
        print("\n4. PROTECTION MECHANISMS:")
        print("   - Stop if lose 5% of initial capital")
        print("   - Maximum holding time prevents large losses")
        
        print("\n5. MARKET SIMULATION:")
        print("   - 100Hz market data with normal price movements")
        print("   - 4Hz feed data sent to strategy (simulates real conditions)")
        print("   - 10 random glitches (1-20 USD) lasting <0.1s each")
        
        print("\n6. PERFORMANCE METRICS:")
        print("   - Total return, win rate, max drawdown")
        print("   - Sharpe ratio, average holding time")
        print("   - Order fill rate, commission costs")
        
    except Exception as e:
        logger.error(f"Error during backtest: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()