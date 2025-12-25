#!/usr/bin/env python3
"""
Model monitoring script for the brain stroke detection system.

This script monitors model performance in production, tracking metrics like
prediction accuracy, response times, and data drift. It also provides alerts
for performance degradation and model drift. The system supports both CT and MRI scans.
"""

import os
import sys
import json
import time
import logging
from datetime import datetime, timedelta
from collections import defaultdict, deque
import numpy as np
import pandas as pd
from threading import Thread, Lock
import sqlite3

# Add the src directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('model_monitor.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger('ModelMonitor')

class ModelMonitor:
    """Class to monitor model performance in production."""
    
    def __init__(self, db_path='monitoring.db', alert_threshold=0.05):
        """Initialize the model monitor."""
        self.db_path = db_path
        self.alert_threshold = alert_threshold
        self.prediction_history = deque(maxlen=10000)  # Keep last 10k predictions
        self.performance_history = []
        self.data_drift_history = []
        self.lock = Lock()
        
        # Initialize database
        self.init_database()
        
        logger.info("ModelMonitor initialized")
    
    def init_database(self):
        """Initialize SQLite database for storing monitoring data."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create predictions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME,
                model_name TEXT,
                input_hash TEXT,
                predicted_class INTEGER,
                true_class INTEGER,
                confidence REAL,
                processing_time REAL,
                metadata TEXT
            )
        ''')
        
        # Create performance_metrics table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS performance_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME,
                model_name TEXT,
                metric_name TEXT,
                metric_value REAL,
                window_size INTEGER
            )
        ''')
        
        # Create alerts table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME,
                alert_type TEXT,
                message TEXT,
                severity TEXT,
                resolved BOOLEAN DEFAULT FALSE
            )
        ''')
        
        conn.commit()
        conn.close()
        logger.info("Database initialized")
    
    def log_prediction(self, model_name, input_data, prediction, true_class=None, 
                      processing_time=None, metadata=None):
        """
        Log a prediction for monitoring.
        
        Args:
            model_name (str): Name of the model that made the prediction
            input_data (array): Input data (for hashing)
            prediction (dict): Prediction result with keys like 'predicted_class', 'prob'
            true_class (int, optional): True class label if available
            processing_time (float, optional): Time taken to make prediction
            metadata (dict, optional): Additional metadata
        """
        with self.lock:
            # Create input hash for tracking data drift
            input_hash = str(hash(str(input_data.tobytes())))[:16] if hasattr(input_data, 'tobytes') else str(hash(str(input_data)))[:16]
            
            # Extract prediction info
            predicted_class = prediction.get('predicted_class', -1)
            confidence = prediction.get('prob', 0.0)
            
            # Store in memory
            pred_record = {
                'timestamp': datetime.now(),
                'model_name': model_name,
                'input_hash': input_hash,
                'predicted_class': predicted_class,
                'true_class': true_class,
                'confidence': confidence,
                'processing_time': processing_time,
                'metadata': json.dumps(metadata) if metadata else '{}'
            }
            self.prediction_history.append(pred_record)
            
            # Store in database
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO predictions 
                (timestamp, model_name, input_hash, predicted_class, true_class, 
                 confidence, processing_time, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                pred_record['timestamp'],
                pred_record['model_name'],
                pred_record['input_hash'],
                pred_record['predicted_class'],
                pred_record['true_class'],
                pred_record['confidence'],
                pred_record['processing_time'],
                pred_record['metadata']
            ))
            
            conn.commit()
            conn.close()
            
            logger.debug(f"Logged prediction for {model_name}")
    
    def compute_performance_metrics(self, window_hours=24):
        """
        Compute performance metrics for the last N hours.
        
        Args:
            window_hours (int): Time window in hours to compute metrics for
        """
        with self.lock:
            # Get recent predictions
            cutoff_time = datetime.now() - timedelta(hours=window_hours)
            recent_predictions = [
                pred for pred in self.prediction_history 
                if pred['timestamp'] >= cutoff_time and pred['true_class'] is not None
            ]
            
            if len(recent_predictions) < 10:
                logger.warning("Not enough labeled predictions for performance metrics")
                return {}
            
            # Group by model
            model_predictions = defaultdict(list)
            for pred in recent_predictions:
                model_predictions[pred['model_name']].append(pred)
            
            metrics = {}
            
            # Compute metrics for each model
            for model_name, preds in model_predictions.items():
                true_labels = [p['true_class'] for p in preds]
                pred_labels = [p['predicted_class'] for p in preds]
                confidences = [p['confidence'] for p in preds]
                processing_times = [p['processing_time'] for p in preds if p['processing_time'] is not None]
                
                # Accuracy metrics
                accuracy = np.mean([1 if t == p else 0 for t, p in zip(true_labels, pred_labels)])
                
                # Confidence metrics
                avg_confidence = np.mean(confidences)
                confidence_std = np.std(confidences)
                
                # Processing time metrics
                avg_processing_time = np.mean(processing_times) if processing_times else 0
                processing_time_std = np.std(processing_times) if processing_times else 0
                
                # Store metrics
                model_metrics = {
                    'accuracy': float(accuracy),
                    'avg_confidence': float(avg_confidence),
                    'confidence_std': float(confidence_std),
                    'avg_processing_time': float(avg_processing_time),
                    'processing_time_std': float(processing_time_std),
                    'sample_count': len(preds)
                }
                
                metrics[model_name] = model_metrics
                
                # Store in database
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                
                timestamp = datetime.now()
                for metric_name, metric_value in model_metrics.items():
                    cursor.execute('''
                        INSERT INTO performance_metrics 
                        (timestamp, model_name, metric_name, metric_value, window_size)
                        VALUES (?, ?, ?, ?, ?)
                    ''', (timestamp, model_name, metric_name, metric_value, window_hours))
                
                conn.commit()
                conn.close()
                
                logger.info(f"Computed metrics for {model_name}: {model_metrics}")
            
            self.performance_history.append({
                'timestamp': datetime.now(),
                'window_hours': window_hours,
                'metrics': metrics
            })
            
            return metrics
    
    def detect_performance_degradation(self, current_metrics, baseline_metrics=None, threshold=None):
        """
        Detect performance degradation by comparing current metrics to baseline.
        
        Args:
            current_metrics (dict): Current performance metrics
            baseline_metrics (dict, optional): Baseline metrics for comparison
            threshold (float, optional): Alert threshold (default: self.alert_threshold)
            
        Returns:
            list: List of alerts
        """
        if threshold is None:
            threshold = self.alert_threshold
            
        alerts = []
        
        # If no baseline, use historical average
        if baseline_metrics is None and self.performance_history:
            # Calculate average of last 10 performance records
            recent_history = self.performance_history[-10:]
            if recent_history:
                baseline_metrics = {}
                model_names = set()
                for record in recent_history:
                    for model_name in record['metrics'].keys():
                        model_names.add(model_name)
                
                for model_name in model_names:
                    baseline_metrics[model_name] = {}
                    metric_names = set()
                    for record in recent_history:
                        if model_name in record['metrics']:
                            for metric_name in record['metrics'][model_name].keys():
                                metric_names.add(metric_name)
                    
                    for metric_name in metric_names:
                        values = []
                        for record in recent_history:
                            if model_name in record['metrics'] and metric_name in record['metrics'][model_name]:
                                values.append(record['metrics'][model_name][metric_name])
                        if values:
                            baseline_metrics[model_name][metric_name] = np.mean(values)
        
        if baseline_metrics is None:
            logger.info("No baseline metrics available for comparison")
            return alerts
        
        # Compare current metrics to baseline
        for model_name, metrics in current_metrics.items():
            if model_name in baseline_metrics:
                baseline_model_metrics = baseline_metrics[model_name]
                for metric_name, current_value in metrics.items():
                    if metric_name in baseline_model_metrics:
                        baseline_value = baseline_model_metrics[metric_name]
                        # For accuracy and confidence, degradation means decrease
                        # For processing time, degradation means increase
                        if metric_name in ['accuracy', 'avg_confidence']:
                            change = (baseline_value - current_value) / baseline_value if baseline_value != 0 else 0
                            is_degraded = change > threshold
                        elif metric_name in ['avg_processing_time']:
                            change = (current_value - baseline_value) / baseline_value if baseline_value != 0 else 0
                            is_degraded = change > threshold
                        else:
                            # For other metrics, check both directions
                            change = abs(current_value - baseline_value) / baseline_value if baseline_value != 0 else 0
                            is_degraded = change > threshold
                        
                        if is_degraded:
                            alert_msg = (f"Performance degradation detected in {model_name}.{metric_name}: "
                                       f"current={current_value:.4f}, baseline={baseline_value:.4f}, "
                                       f"change={change:.2%}")
                            alerts.append({
                                'type': 'performance_degradation',
                                'model': model_name,
                                'metric': metric_name,
                                'message': alert_msg,
                                'severity': 'warning' if change > threshold * 2 else 'info'
                            })
                            logger.warning(alert_msg)
        
        return alerts
    
    def detect_data_drift(self, window_size=1000):
        """
        Detect data drift by analyzing input hash distribution.
        
        Args:
            window_size (int): Number of recent predictions to analyze
            
        Returns:
            dict: Drift analysis results
        """
        with self.lock:
            if len(self.prediction_history) < window_size:
                logger.info(f"Not enough predictions for drift detection (need {window_size}, have {len(self.prediction_history)})")
                return {}
            
            # Get recent predictions
            recent_predictions = list(self.prediction_history)[-window_size:]
            
            # Analyze input hash distribution
            hash_counts = defaultdict(int)
            for pred in recent_predictions:
                hash_counts[pred['input_hash']] += 1
            
            # Calculate entropy of hash distribution
            total_predictions = len(recent_predictions)
            probabilities = [count / total_predictions for count in hash_counts.values()]
            entropy = -sum(p * np.log(p) for p in probabilities if p > 0)
            
            # Expected entropy for uniform distribution
            expected_entropy = np.log(len(hash_counts))
            
            # Drift score (0 = no drift, 1 = maximum drift)
            drift_score = 1 - (entropy / expected_entropy) if expected_entropy > 0 else 0
            
            drift_result = {
                'drift_score': float(drift_score),
                'unique_inputs': len(hash_counts),
                'total_predictions': total_predictions,
                'entropy': float(entropy),
                'expected_entropy': float(expected_entropy)
            }
            
            self.data_drift_history.append({
                'timestamp': datetime.now(),
                'window_size': window_size,
                'result': drift_result
            })
            
            if drift_score > 0.7:  # High drift threshold
                logger.warning(f"High data drift detected: {drift_result}")
            elif drift_score > 0.5:  # Medium drift threshold
                logger.info(f"Medium data drift detected: {drift_result}")
            
            return drift_result
    
    def generate_alert(self, alert_type, message, severity='info'):
        """
        Generate an alert and store it in the database.
        
        Args:
            alert_type (str): Type of alert
            message (str): Alert message
            severity (str): Severity level (info, warning, error)
        """
        alert = {
            'timestamp': datetime.now(),
            'alert_type': alert_type,
            'message': message,
            'severity': severity,
            'resolved': False
        }
        
        # Store in database
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO alerts (timestamp, alert_type, message, severity, resolved)
            VALUES (?, ?, ?, ?, ?)
        ''', (alert['timestamp'], alert['alert_type'], alert['message'], alert['severity'], alert['resolved']))
        
        conn.commit()
        conn.close()
        
        logger.log(
            logging.INFO if severity == 'info' else 
            logging.WARNING if severity == 'warning' else 
            logging.ERROR, 
            f"Alert generated: {message}"
        )
        
        return alert
    
    def get_recent_alerts(self, limit=100, unresolved_only=True):
        """
        Get recent alerts from the database.
        
        Args:
            limit (int): Maximum number of alerts to return
            unresolved_only (bool): Only return unresolved alerts
            
        Returns:
            list: List of alerts
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        query = "SELECT * FROM alerts ORDER BY timestamp DESC LIMIT ?"
        params = [limit]
        
        if unresolved_only:
            query = "SELECT * FROM alerts WHERE resolved = 0 ORDER BY timestamp DESC LIMIT ?"
        
        cursor.execute(query, params)
        rows = cursor.fetchall()
        
        alerts = []
        for row in rows:
            alert = {
                'id': row[0],
                'timestamp': row[1],
                'alert_type': row[2],
                'message': row[3],
                'severity': row[4],
                'resolved': bool(row[5])
            }
            alerts.append(alert)
        
        conn.close()
        return alerts
    
    def resolve_alert(self, alert_id):
        """
        Mark an alert as resolved.
        
        Args:
            alert_id (int): ID of the alert to resolve
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            UPDATE alerts SET resolved = 1 WHERE id = ?
        ''', (alert_id,))
        
        conn.commit()
        conn.close()
        
        logger.info(f"Alert {alert_id} marked as resolved")

# Example usage
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Monitor brain stroke detection models')
    parser.add_argument('--continuous', action='store_true', help='Run continuous monitoring')
    parser.add_argument('--check-interval', type=int, default=3600, help='Check interval in seconds (default: 3600)')
    parser.add_argument('--db-path', type=str, default='monitoring.db', help='Database path')
    
    args = parser.parse_args()
    
    # Initialize monitor
    monitor = ModelMonitor(db_path=args.db_path)
    
    if args.continuous:
        print("Starting continuous monitoring...")
        print(f"Check interval: {args.check_interval} seconds")
        print("Press Ctrl+C to stop")
        
        try:
            while True:
                # Compute performance metrics
                metrics = monitor.compute_performance_metrics()
                
                # Detect performance degradation
                alerts = monitor.detect_performance_degradation(metrics)
                for alert in alerts:
                    monitor.generate_alert(
                        alert['type'], 
                        alert['message'], 
                        alert['severity']
                    )
                
                # Detect data drift
                drift = monitor.detect_data_drift()
                if drift and drift['drift_score'] > 0.5:
                    monitor.generate_alert(
                        'data_drift',
                        f"Data drift detected: score={drift['drift_score']:.2f}",
                        'warning' if drift['drift_score'] > 0.7 else 'info'
                    )
                
                print(f"Monitoring check completed at {datetime.now()}")
                time.sleep(args.check_interval)
        except KeyboardInterrupt:
            print("\nMonitoring stopped by user")
    else:
        # Single check
        print("Running single monitoring check...")
        
        # Compute performance metrics
        metrics = monitor.compute_performance_metrics()
        print(f"Performance metrics: {metrics}")
        
        # Detect performance degradation
        alerts = monitor.detect_performance_degradation(metrics)
        for alert in alerts:
            print(f"Alert: {alert['message']}")
        
        # Detect data drift
        drift = monitor.detect_data_drift()
        print(f"Data drift: {drift}")
        
        print("Monitoring check completed")