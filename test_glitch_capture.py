#!/usr/bin/env python3
"""
Test script to verify that the gold trading strategy can capture glitches
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import logging
from datetime import datetime, timedelta
import time
import random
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

class SimpleGoldStrategy:
    """
    Simplified version to test glitch capture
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
        self.min_holding_time = 0.5  # Minimum holding time in seconds
        self.max_holding_time = 5.0  # Maximum holding time in seconds
        self.take_profit_threshold = 6.0  # Take profit at 60% of hedge distance (60% of 10 USD = 6 USD)
        
        # Market parameters
        self.market_freq = 100  # 100 Hz market data (100 ticks per second)
        self.feed_freq = 4      # 4 Hz feed data (4 ticks per second sent to strategy)
        
        # Initialize state variables
        self.current_price = 4000.0  # Starting price
        self.current_time = datetime.now()
        self.capital = self.initial_capital
        self.positions = []  # List of closed positions
        self.current_position = None  # Current open position
        self.active_buy_order = None  # Currently active buy order
        self.active_sell_order = None  # Currently active sell order
        self.trade_log = []  # Log of all trades
        self.order_log = []  # Log of all orders placed
        self.pnl_history = []  # Track P&L over time
        self.time_history = []  # Track time for P&L plotting
        self.total_commission = 0  # Total commission paid
        
        # Stats
        self.total_orders_placed = 0
        self.total_orders_filled = 0
        self.total_orders_cancelled = 0
        self.total_profit = 0
        self.total_loss = 0
        self.win_count = 0
        self.loss_count = 0
        self.avg_holding_time = 0
        self.total_holding_time = 0

    def place_order(self, price: float, side: str) -> Order:
        """Place an order"""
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
        })
        
        self.total_orders_placed += 1
        
        if side == 'buy':
            self.active_buy_order = order
        else:  # sell
            self.active_sell_order = order
            
        logger.debug(f"Order {order.id} placed at {price:.2f} ({side})")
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

    def close_position(self, close_price: float):
        """Close current position"""
        if self.current_position is None:
            return
            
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

    def simulate_with_glitch(self):
        """Simulate market data with a known glitch to test capture"""
        logger.info("Testing glitch capture capability...")
        
        # Generate normal market data
        time_step = 1.0 / self.market_freq
        duration = 10  # 10 seconds
        num_ticks = int(duration * self.market_freq)
        
        # Start with base price
        prices = [4000.0]  # Starting price
        
        # Generate random walk
        for i in range(1, num_ticks):
            # Small random movement
            movement = np.random.normal(0, 0.02)  # 0.02 USD standard deviation
            new_price = prices[-1] + movement
            # Round to tick size
            new_price = round(new_price / self.tick_size) * self.tick_size
            prices.append(new_price)
        
        # Insert a glitch at specific time (around 5 seconds in)
        glitch_start_idx = int(5 * self.market_freq)  # Around 5 seconds
        glitch_magnitude = 15  # 15 USD glitch
        
        # Apply glitch (sharp move and quick recovery)
        original_price = prices[glitch_start_idx]
        glitch_price = original_price - glitch_magnitude  # Downward glitch (for sell order)
        
        # Apply glitch for 0.1 seconds (10 ticks at 100Hz)
        glitch_duration = int(0.1 * self.market_freq)
        for j in range(glitch_start_idx, min(glitch_start_idx + glitch_duration, len(prices))):
            prices[j] = glitch_price
        
        # Recovery pattern (linear back to normal)
        recovery_start = glitch_start_idx + glitch_duration
        recovery_duration = int(0.1 * self.market_freq)  # Another 0.1s to recover
        for k in range(recovery_start, min(recovery_start + recovery_duration, len(prices))):
            progress = (k - recovery_start) / recovery_duration
            prices[k] = original_price - (1 - progress) * glitch_magnitude
        
        logger.info(f"Inserted a {glitch_magnitude} USD glitch at index {glitch_start_idx}")
        
        # Place orders around market price
        initial_buy_price = 4000.0 - self.hedge_distance  # 3990.0
        initial_sell_price = 4000.0 + self.hedge_distance  # 4010.0
        
        buy_order = self.place_order(initial_buy_price, 'buy')
        sell_order = self.place_order(initial_sell_price, 'sell')
        
        logger.info(f"Placed buy order at {initial_buy_price}, sell order at {initial_sell_price}")
        
        # Process the market data
        for i, price in enumerate(prices):
            self.current_price = price
            self.current_time = datetime.now() + timedelta(seconds=i*time_step)
            
            # Check for executions
            self.check_for_execution(price)
            
            # If we captured the glitch, exit the loop
            if self.current_position is not None:
                logger.info(f"Glitch captured! Position opened at {self.current_position.entry_price}")
                # Close position immediately for this test
                self.close_position(price)
                break
        
        logger.info(f"Simulation completed. Total trades: {len(self.positions)}")
        if self.positions:
            logger.info(f"Position P&L: {self.positions[0].pnl:.2f}")
        
        return len(self.positions) > 0

def main():
    """Test the glitch capture capability"""
    print("Testing Gold Strategy Glitch Capture Capability")
    print("="*50)
    
    strategy = SimpleGoldStrategy()
    success = strategy.simulate_with_glitch()
    
    if success:
        print("\n✓ SUCCESS: Strategy successfully captured a glitch!")
        print(f"Trades executed: {len(strategy.positions)}")
        if strategy.positions:
            pos = strategy.positions[0]
            print(f"P&L: ${pos.pnl:.2f}")
            print(f"Holding time: {pos.exit_time - pos.entry_time}")
    else:
        print("\n✗ FAILED: Strategy did not capture the glitch")
        print("This may indicate an issue with order execution logic")

if __name__ == "__main__":
    main()