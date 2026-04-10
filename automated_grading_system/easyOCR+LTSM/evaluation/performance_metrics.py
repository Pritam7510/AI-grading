import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import seaborn as sns
import pandas as pd
import numpy as np
import os
import logging
from sklearn.metrics import (classification_report, confusion_matrix, 
                            precision_recall_curve, roc_curve, auc,
                            accuracy_score, precision_score, recall_score, f1_score)

logger = logging.getLogger(__name__)

# Create reports directory if it doesn't exist
reports_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'reports')
os.makedirs(reports_dir, exist_ok=True)

def generate_performance_report(y_true, y_pred, scores=None):
    """
    Generates comprehensive performance report with visualizations.
    
    Args:
        y_true: True labels (0/1)
        y_pred: Predicted labels (0/1)
        scores: Prediction scores for ROC/PR curves (optional)
    """
    
    # Validate inputs
    if not y_true or not y_pred:
        logger.error("y_true or y_pred is empty! Cannot generate report.")
        print("Error: y_true or y_pred is empty")
        return
    
    if len(y_true) != len(y_pred):
        logger.error(f"Length mismatch: y_true={len(y_true)}, y_pred={len(y_pred)}")
        print("Error: y_true and y_pred must have same length")
        return
    
    try:
        # Convert to numpy arrays
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        logger.info(f"Generating performance report for {len(y_true)} predictions")
        logger.info(f"y_true: {y_true}, y_pred: {y_pred}")
        
        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        
        logger.info(f"Accuracy: {accuracy:.2f}, Precision: {precision:.2f}, Recall: {recall:.2f}, F1: {f1:.2f}")
        
        # Generate classification report
        report = classification_report(y_true, y_pred, output_dict=True)
        conf_matrix = confusion_matrix(y_true, y_pred)
        
        # Print metrics to console
        print("\n" + "="*60)
        print("PERFORMANCE METRICS REPORT")
        print("="*60)
        print(f"Total Predictions: {len(y_true)}")
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        print("\nConfusion Matrix:")
        print(conf_matrix)
        print("\n" + classification_report(y_true, y_pred))
        print("="*60 + "\n")
        
        # Create figure with subplots
        fig = plt.figure(figsize=(16, 12))
        
        # 1. Confusion Matrix
        ax1 = plt.subplot(2, 3, 1)
        sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Incorrect (0)', 'Correct (1)'],
                    yticklabels=['Incorrect (0)', 'Correct (1)'],
                    cbar=True, ax=ax1)
        ax1.set_xlabel('Predicted Label')
        ax1.set_ylabel('True Label')
        ax1.set_title('Confusion Matrix', fontsize=12, fontweight='bold')
        
        # 2. Classification Report Heatmap
        ax2 = plt.subplot(2, 3, 2)
        report_df = pd.DataFrame(report).iloc[:-1, :].T
        sns.heatmap(report_df, annot=True, fmt='.2f', cmap='Greens', ax=ax2, cbar=True)
        ax2.set_title('Classification Report', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Metrics')
        
        # 3. Accuracy, Precision, Recall, F1 Bar Chart
        ax3 = plt.subplot(2, 3, 3)
        metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        metrics_values = [accuracy, precision, recall, f1]
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        bars = ax3.bar(metrics_names, metrics_values, color=colors, alpha=0.7, edgecolor='black')
        ax3.set_ylim([0, 1.0])
        ax3.set_ylabel('Score')
        ax3.set_title('Performance Metrics', fontsize=12, fontweight='bold')
        ax3.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, metrics_values):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # 4. Class Distribution
        ax4 = plt.subplot(2, 3, 4)
        unique, counts = np.unique(y_true, return_counts=True)
        ax4.pie(counts, labels=['Incorrect (0)', 'Correct (1)'], autopct='%1.1f%%',
               colors=['#ff9999', '#66b3ff'], startangle=90)
        ax4.set_title('True Label Distribution', fontsize=12, fontweight='bold')
        
        # 5. Prediction Distribution
        ax5 = plt.subplot(2, 3, 5)
        unique_pred, counts_pred = np.unique(y_pred, return_counts=True)
        ax5.pie(counts_pred, labels=['Incorrect (0)', 'Correct (1)'], autopct='%1.1f%%',
               colors=['#ff9999', '#66b3ff'], startangle=90)
        ax5.set_title('Predicted Label Distribution', fontsize=12, fontweight='bold')
        
        # 6. ROC Curve (if scores available and binary classification)
        ax6 = plt.subplot(2, 3, 6)
        if scores is not None and len(np.unique(y_true)) == 2:
            scores = np.array(scores)
            fpr, tpr, _ = roc_curve(y_true, scores)
            roc_auc = auc(fpr, tpr)
            ax6.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
            ax6.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
            ax6.set_xlim([0.0, 1.0])
            ax6.set_ylim([0.0, 1.05])
            ax6.set_xlabel('False Positive Rate')
            ax6.set_ylabel('True Positive Rate')
            ax6.set_title('ROC Curve', fontsize=12, fontweight='bold')
            ax6.legend(loc="lower right")
            ax6.grid(alpha=0.3)
        else:
            ax6.text(0.5, 0.5, 'ROC Curve\n(Requires scores)', 
                    ha='center', va='center', fontsize=12)
            ax6.set_xlim([0, 1])
            ax6.set_ylim([0, 1])
            ax6.axis('off')
        
        plt.tight_layout()
        
        # Save figure
        output_path = os.path.join(reports_dir, 'performance_report.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"Report saved to {output_path}")
        print(f"Graph saved to: {output_path}")
        
        # Display the plot
        plt.show()
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': conf_matrix,
            'report': report
        }
        
    except Exception as e:
        logger.error(f"Error generating performance report: {e}", exc_info=True)
        print(f"Error: {e}")
        return None
