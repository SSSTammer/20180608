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
    
    def __init__(self, full_day=True):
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
        
        if full_day:
            self.total_time = 24 * 3600  # 24 hours in seconds
            self.num_glitches = 50  # Number of random glitches in 24h
            logger.info("Running FULL DAY simulation (24 hours, 50 glitches) - this may take several minutes...")
        else:
            self.total_time = 60 * 60  # 1 hour in seconds (reduced for memory efficiency)
            self.num_glitches = 10  # Number of random glitches (reduced for demo)
            logger.info("Running DEMO simulation (1 hour, 10 glitches)")
        
        self.total_ticks = self.total_time * self.market_freq  # Total market ticks 
        self.feed_ticks = self.total_time * self.feed_freq     # Total feed ticks
        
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
        """Generate synthetic market data with random glitches - Memory efficient version"""
        logger.info("Generating market data...")
        
        # Generate glitch times
        self.glitch_times = sorted(np.random.uniform(0, self.total_time, self.num_glitches))
        self.glitch_idx = 0  # Index for tracking current glitch
        
        # Create feed data indices (4Hz - every 25th tick from 100Hz)
        total_feed_ticks = int(self.total_time * self.feed_freq)
        feed_interval = self.market_freq // self.feed_freq  # 25 for 100Hz->4Hz
        self.feed_indices = set(range(0, self.total_ticks, feed_interval)[:total_feed_ticks])
        
        logger.info(f"Prepared for {self.total_ticks} market ticks with {self.num_glitches} glitches")
        logger.info(f"Feed will be available at {len(self.feed_indices)} time points")
        
        # Prepare downsampled plot indices
        plot_interval = max(1, self.total_ticks // 10000)  # Limit to ~10k points
        self.plot_indices = set(range(0, self.total_ticks, plot_interval))
        self.plot_times = np.arange(0, self.total_ticks, plot_interval) / self.market_freq
        self.plot_market_data = np.zeros(len(self.plot_times))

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
        
        # Generate market data parameters
        self.generate_market_data()
        
        # Start time for the simulation
        self.start_time = datetime.now().replace(microsecond=0)
        self.current_time = self.start_time
        self.current_price = 4000.0  # Starting price
        current_glitch_idx = 0
        
        # Main backtest loop - process each market tick
        # To speed up the simulation, we'll process in larger chunks
        chunk_size = 10000  # Process 10k ticks at a time
        for chunk_start in range(0, self.total_ticks, chunk_size):
            chunk_end = min(chunk_start + chunk_size, self.total_ticks)
            
            for tick_idx in range(chunk_start, chunk_end):
                # Calculate current market time
                market_time = tick_idx / self.market_freq
                self.current_time = self.start_time + timedelta(seconds=market_time)
                
                # Generate current market price with possible glitch
                # Add small random market movement
                random_move = np.random.normal(0, 0.02)  # Small random movement
                self.current_price += random_move
                
                # Check if we're at a glitch time
                if current_glitch_idx < len(self.glitch_times) and \
                   abs(market_time - self.glitch_times[current_glitch_idx]) < 0.1:  # Glitch lasts 0.1s
                    # Apply glitch - random deviation between 1-20 USD
                    glitch_magnitude = np.random.uniform(1, 20)
                    glitch_direction = 1 if np.random.random() > 0.5 else -1
                    self.current_price += glitch_magnitude * glitch_direction
                    current_glitch_idx += 1
                
                # Check if this tick corresponds to a feed tick (every 25th tick for 4Hz from 100Hz)
                is_feed_tick = tick_idx in self.feed_indices
                current_feed_price = self.current_price
                
                # At feed tick, we can make decisions
                if is_feed_tick:
                    # Check if we should close current position
                    if self.current_position is not None:
                        if self.should_close_position(self.current_price, current_feed_price):
                            self.close_position(self.current_price)
                    
                    # Check for position closure due to stop loss
                    if self.initial_capital - self.capital >= self.initial_capital * self.stop_loss_pct:
                        logger.warning(f"STOP LOSS TRIGGERED: Lost {(self.initial_capital - self.capital) / self.initial_capital * 100:.2f}% of capital")
                        break
                    
                    # Place/reposition orders if needed at feed frequency
                    # Place buy order if not active and not in position
                    if self.active_buy_order is None and self.current_position is None:
                        buy_price = current_feed_price - self.hedge_distance
                        self.place_order(buy_price, 'buy')
                    
                    # Place sell order if not active and not in position
                    if self.active_sell_order is None and self.current_position is None:
                        sell_price = current_feed_price + self.hedge_distance
                        self.place_order(sell_price, 'sell')

                    # Reposition orders if they're too far from market
                    if self.active_buy_order:
                        distance = current_feed_price - self.active_buy_order.price
                        if distance < self.min_hedge_distance or distance > self.max_hedge_distance:
                            self.cancel_order(self.active_buy_order)
                            buy_price = current_feed_price - self.hedge_distance
                            self.place_order(buy_price, 'buy')

                    if self.active_sell_order:
                        distance = self.active_sell_order.price - current_feed_price
                        if distance < self.min_hedge_distance or distance > self.max_hedge_distance:
                            self.cancel_order(self.active_sell_order)
                            sell_price = current_feed_price + self.hedge_distance
                            self.place_order(sell_price, 'sell')
                
                # Check for order execution at market frequency (every tick)
                self.check_for_execution(self.current_price)
                
                # Track P&L for plotting (only sample periodically to save memory)
                if tick_idx % 10000 == 0:  # Sample every 10k ticks to save memory
                    current_pnl = self.capital - self.initial_capital
                    self.pnl_history.append(current_pnl)
                    self.time_history.append(market_time)

                # Record plot data periodically to avoid memory issues
                if tick_idx in self.plot_indices:
                    plot_idx = list(self.plot_indices).index(tick_idx)
                    if plot_idx < len(self.plot_market_data):
                        self.plot_market_data[plot_idx] = self.current_price
            
            # Progress indicator
            progress = (chunk_end / self.total_ticks) * 100
            if chunk_end % (self.total_ticks // 10) == 0:  # Log every 10%
                logger.info(f"Progress: {progress:.1f}%")

        logger.info("Backtest completed!")
        logger.info(f"Final capital: ${self.capital:,.2f}")
        logger.info(f"Net P&L: ${self.capital - self.initial_capital:.2f}")

    def calculate_statistics(self):
        """Calculate performance statistics"""
        logger.info("\n" + "="*50)
        logger.info("BACKTEST STATISTICS")
        logger.info("="*50)
        
        total_return = ((self.capital - self.initial_capital) / self.initial_capital) * 100
        net_pnl = self.capital - self.initial_capital
        total_trades = len(self.positions)
        win_rate = (self.win_count / total_trades * 100) if total_trades > 0 else 0
        avg_holding_time = (self.total_holding_time / total_trades) if total_trades > 0 else 0
        total_commission = self.total_commission
        max_drawdown = abs(min([0] + [pnl for pnl in [pos.pnl for pos in self.positions]])) if self.positions else 0
        
        # Calculate Sharpe ratio (simplified)
        if len(self.pnl_history) > 1:
            returns = np.diff([self.initial_capital] + self.pnl_history) / self.initial_capital
            if np.std(returns) != 0:
                sharpe_ratio = np.mean(returns) / np.std(returns) * np.sqrt(252 * 24 * 3600)  # Annualized
            else:
                sharpe_ratio = 0
        else:
            sharpe_ratio = 0
        
        logger.info(f"Total Return: {total_return:.2f}%")
        logger.info(f"Net P&L: ${net_pnl:.2f}")
        logger.info(f"Total Trades: {total_trades}")
        logger.info(f"Win Rate: {win_rate:.2f}%")
        logger.info(f"Average Holding Time: {avg_holding_time:.3f}s")
        logger.info(f"Total Commission Paid: ${total_commission:.2f}")
        logger.info(f"Max Drawdown: ${max_drawdown:.2f}")
        logger.info(f"Sharpe Ratio: {sharpe_ratio:.2f}")
        
        logger.info("\nOrder Statistics:")
        logger.info(f"Total Orders Placed: {self.total_orders_placed}")
        logger.info(f"Total Orders Filled: {self.total_orders_filled}")
        logger.info(f"Total Orders Cancelled: {self.total_orders_cancelled}")
        
        logger.info("\nProfit/Loss Analysis:")
        logger.info(f"Total Profit: ${max(0, self.total_profit):.2f}")
        logger.info(f"Total Loss: ${min(0, self.total_loss):.2f}")
        logger.info(f"Profit Factor: {abs(self.total_profit/self.total_loss) if self.total_loss != 0 else float('inf'):.2f}")

    def plot_results_static(self):
        """Create static matplotlib chart showing the results"""
        if not self.pnl_history:
            logger.warning("No P&L history to plot")
            return
            
        fig, axes = plt.subplots(3, 1, figsize=(15, 12))
        
        # Plot portfolio value
        axes[0].plot(self.time_history, [self.initial_capital + pnl for pnl in self.pnl_history], label='Portfolio Value', color='blue')
        axes[0].set_title('Portfolio Value Over Time')
        axes[0].set_ylabel('Value (USD)')
        axes[0].grid(True)
        axes[0].legend()
        
        # Plot price action with downsampled data
        if len(self.time_history) > 0:
            time_range = [self.start_time + timedelta(seconds=t) for t in self.plot_times[:len(self.plot_market_data)]]
            axes[1].plot(time_range, self.plot_market_data, label='Gold Price', color='green')
        else:
            # If no time history, just use the plot times directly
            axes[1].plot(self.plot_times, self.plot_market_data, label='Gold Price', color='green')
        axes[1].set_title('Price Action')
        axes[1].set_ylabel('Price (USD)')
        axes[1].grid(True)
        axes[1].legend()
        
        # Add order markers
        if self.order_log:
            buy_orders = [(log['time'], log['price']) for log in self.order_log if log['type'] == 'ORDER_PLACED' and log['side'] == 'buy']
            sell_orders = [(log['time'], log['price']) for log in self.order_log if log['type'] == 'ORDER_PLACED' and log['side'] == 'sell']
            
            if buy_orders:
                times, prices = zip(*buy_orders)
                axes[1].scatter(times, prices, marker='^', color='red', s=50, label='Buy Orders', zorder=5)
            
            if sell_orders:
                times, prices = zip(*sell_orders)
                axes[1].scatter(times, prices, marker='v', color='blue', s=50, label='Sell Orders', zorder=5)
        
        # Add position markers
        if self.positions:
            entry_times = []
            entry_prices = []
            colors = []
            
            for pos in self.positions:
                entry_times.append(pos.entry_time)
                entry_prices.append(pos.entry_price)
                colors.append('lime' if pos.pnl > 0 else 'tomato')
            
            if entry_times:
                axes[1].scatter(entry_times, entry_prices, marker='o', c=colors, s=80, label='Position Entries', zorder=6)
        
        axes[1].legend()
        
        # Add P&L histogram
        pnl_values = [pos.pnl for pos in self.positions]
        if pnl_values:
            axes[2].hist(pnl_values, bins=30, alpha=0.7, edgecolor='black')
            axes[2].set_title('P&L Distribution')
            axes[2].set_xlabel('P&L (USD)')
            axes[2].set_ylabel('Frequency')
            axes[2].grid(True)
        else:
            axes[2].text(0.5, 0.5, 'No trades executed', horizontalalignment='center', verticalalignment='center', transform=axes[2].transAxes)
            axes[2].set_title('P&L Distribution')

        plt.tight_layout()
        plt.savefig('gold_strategy_full_day_results.png', dpi=150, bbox_inches='tight')
        logger.info("Full day results plot saved to gold_strategy_full_day_results.png")
        plt.show()

def main():
    """Main function to run the backtest"""
    print("Gold Trading Strategy Backtest - FULL DAY SIMULATION")
    print("="*60)
    print("Strategy: Capture micro flash crashes/erroneous trades in gold market")
    print("- Place orders around market price (±10 USD)")
    print("- Profit when prices deviate rapidly (glitches)")
    print("- Use 100Hz market data with 4Hz feed to strategy")
    print("- Leverage: 15x, Commission: $0.7 per trade")
    print("- Time period: 24 hours with 50 random glitches")
    print("="*60)
    
    try:
        # Create backtest instance
        backtest = GoldStrategyBacktest(full_day=True)
        
        # Run backtest
        start_time = time.time()
        backtest.run_backtest()
        end_time = time.time()
        
        # Calculate statistics
        backtest.calculate_statistics()
        print(f"\nBacktest completed in {end_time - start_time:.2f} seconds")
        
        # Plot results
        backtest.plot_results_static()
        
        print("\n1. STRATEGY OVERVIEW:")
        print("   - Hedge distance: ±10 USD from market price")
        print("   - Range maintenance: 8-12 USD from market")
        print("   - Position size: 0.01 lot (1 oz)")
        
        print("\n2. ORDER PLACEMENT LOGIC:")
        print("   - Place buy orders below market, sell orders above")
        print("   - Only one position at a time (wait for close before new order)")
        print("   - Orders repositioned to maintain distance from market")
        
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
        print("   - 50 random glitches (1-20 USD) lasting <0.1s each")
        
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