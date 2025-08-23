#!/usr/bin/env python3
"""
Crop and Weed Classification Script
This script performs the same operations as the notebook but without pip install issues.
"""

import os
import shutil
import random
import numpy as np
import matplotlib.pyplot as plt

# Import TensorFlow and Keras
import tensorflow as tf
from tensorflow import keras
from keras import Sequential
from keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, BatchNormalization, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import roc_curve, confusion_matrix, ConfusionMatrixDisplay

def main():
    print("=" * 60)
    print("CROP AND WEED CLASSIFICATION")
    print("=" * 60)
    
    # Step 1: Check current directory and data
    print("\n1. Checking data structure...")
    print(f"Current working directory: {os.getcwd()}")
    print(f"Data folder contents: {os.listdir('data')}")
    
    # Step 2: Split data into train and test
    print("\n2. Splitting data into train and test sets...")
    base_path = 'data'
    categories = ['Crop', 'weeds']
    split_ratio = 0.8
    
    # Create train and test directories
    train_dir = 'train'
    test_dir = 'test'
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)
    
    for category in categories:
        source_folder = os.path.join(base_path, category)
        train_folder = os.path.join(train_dir, category)
        test_folder = os.path.join(test_dir, category)
        
        os.makedirs(train_folder, exist_ok=True)
        os.makedirs(test_folder, exist_ok=True)
        
        files = [f for f in os.listdir(source_folder) if f.lower().endswith('.jpg')]
        random.shuffle(files)
        split_idx = int(len(files) * split_ratio)
        train_files = files[:split_idx]
        test_files = files[split_idx:]
        
        for f in train_files:
            shutil.copy2(os.path.join(source_folder, f), os.path.join(train_folder, f))
        for f in test_files:
            shutil.copy2(os.path.join(source_folder, f), os.path.join(test_folder, f))
    
    print("Data split completed!")
    
    # Step 3: Verify split
    print("\n3. Verifying data split...")
    for category in categories:
        train_path = os.path.join(train_dir, category)
        test_path = os.path.join(test_dir, category)
        print(f"{category} - Train: {len(os.listdir(train_path))} files, Test: {len(os.listdir(test_path))} files")
    
    # Step 4: Create data generators
    print("\n4. Creating data generators...")
    train_datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.8,1.2],
        zoom_range=0.2
    )
    test_datagen = ImageDataGenerator()
    
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(256, 256),
        batch_size=32,
        class_mode='binary',
    )
    validation_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=(256, 256),
        shuffle=False,
        batch_size=32,
        class_mode='binary'
    )
    
    print(f"Class indices: {train_generator.class_indices}")
    
    # Step 5: Create and compile model
    print("\n5. Creating CNN model...")
    model = Sequential([
        Conv2D(32, kernel_size=(3,3), padding='valid', activation='relu', input_shape=(256,256,3)),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2,2), strides=2, padding='valid'),
        
        Conv2D(64, kernel_size=(3,3), padding='valid', activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2,2), strides=2, padding='valid'),
        
        Conv2D(128, kernel_size=(3,3), padding='valid', activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2,2), strides=2, padding='valid'),
        
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])
    
    optimizer = Adam(learning_rate=0.0001)
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    
    print("Model summary:")
    model.summary()
    
    # Step 6: Train the model
    print("\n6. Training the model...")
    print("This will take some time. Training for 10 epochs...")
    
    history = model.fit(
        train_generator,
        steps_per_epoch=100,
        epochs=10,
        validation_data=validation_generator,
        validation_steps=50
    )
    
    # Step 7: Plot training results
    print("\n7. Plotting training results...")
    
    # Plot accuracy
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], color='red', label='train')
    plt.plot(history.history['val_accuracy'], color='blue', label='validation')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], color='red', label='train')
    plt.plot(history.history['val_loss'], color='blue', label='validation')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.show()
    
    # Step 8: Evaluate the model
    print("\n8. Evaluating the model...")
    
    # Get predictions
    val_probs = model.predict(validation_generator)
    val_true = validation_generator.classes
    
    # Calculate optimal threshold using G-mean
    fpr, tpr, thresholds = roc_curve(val_true, val_probs)
    gmeans = np.sqrt(tpr * (1 - fpr))
    optimal_idx = np.argmax(gmeans)
    optimal_threshold = thresholds[optimal_idx]
    
    print(f"Optimal threshold: {optimal_threshold:.4f}")
    
    # Apply threshold to predictions
    val_preds = (val_probs >= optimal_threshold).astype(int)
    
    # Confusion matrix
    cm = confusion_matrix(val_true, val_preds)
    print("\nConfusion Matrix with Optimal Threshold:")
    print(cm)
    
    # Calculate metrics
    tn, fp, fn, tp = cm.ravel()
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    print(f"\nModel Performance Metrics:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1_score:.4f}")
    print(f"Specificity: {specificity:.4f}")
    
    # Step 9: Create comprehensive visualization plots
    print("\n9. Creating comprehensive visualization plots...")
    
    # Create a large figure with multiple subplots
    plt.figure(figsize=(20, 12))
    
    # Plot 1: ROC Curve
    plt.subplot(2, 3, 1)
    plt.plot(fpr, tpr, color='blue', linewidth=2, label=f'ROC Curve (AUC = {np.trapezoid(tpr, fpr):.3f})')
    plt.plot([0, 1], [0, 1], color='red', linestyle='--', label='Random Classifier')
    plt.scatter(fpr[optimal_idx], tpr[optimal_idx], color='red', s=100, zorder=5, 
                label=f'Optimal Threshold ({optimal_threshold:.3f})')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Precision-Recall Curve
    plt.subplot(2, 3, 2)
    from sklearn.metrics import precision_recall_curve
    precision_curve, recall_curve, _ = precision_recall_curve(val_true, val_probs)
    plt.plot(recall_curve, precision_curve, color='green', linewidth=2, 
             label=f'PR Curve (AUC = {np.trapezoid(precision_curve, recall_curve):.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Confusion Matrix
    plt.subplot(2, 3, 3)
    labels = ['Crop', 'Weed']
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(cmap=plt.cm.Blues, ax=plt.gca())
    plt.title(f'Confusion Matrix\nThreshold: {optimal_threshold:.3f}')
    
    # Plot 4: Threshold Analysis
    plt.subplot(2, 3, 4)
    # Calculate metrics for different thresholds
    threshold_range = np.linspace(0, 1, 100)
    accuracies = []
    precisions = []
    recalls = []
    f1_scores = []
    
    for threshold in threshold_range:
        preds = (val_probs >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(val_true, preds).ravel()
        
        acc = (tp + tn) / (tp + tn + fp + fn)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0
        
        accuracies.append(acc)
        precisions.append(prec)
        recalls.append(rec)
        f1_scores.append(f1)
    
    plt.plot(threshold_range, accuracies, label='Accuracy', linewidth=2)
    plt.plot(threshold_range, precisions, label='Precision', linewidth=2)
    plt.plot(threshold_range, recalls, label='Recall', linewidth=2)
    plt.plot(threshold_range, f1_scores, label='F1-Score', linewidth=2)
    plt.axvline(x=optimal_threshold, color='red', linestyle='--', 
                label=f'Optimal Threshold ({optimal_threshold:.3f})')
    plt.xlabel('Threshold')
    plt.ylabel('Score')
    plt.title('Metrics vs Threshold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 5: Prediction Distribution
    plt.subplot(2, 3, 5)
    # Separate predictions for each class
    crop_probs = val_probs[val_true == 0]
    weed_probs = val_probs[val_true == 1]
    
    plt.hist(crop_probs, bins=30, alpha=0.7, label='Crop', color='green', density=True)
    plt.hist(weed_probs, bins=30, alpha=0.7, label='Weed', color='red', density=True)
    plt.axvline(x=optimal_threshold, color='black', linestyle='--', linewidth=2,
                label=f'Threshold ({optimal_threshold:.3f})')
    plt.xlabel('Predicted Probability')
    plt.ylabel('Density')
    plt.title('Prediction Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 6: Performance Metrics Summary
    plt.subplot(2, 3, 6)
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Specificity']
    values = [accuracy, precision, recall, f1_score, specificity]
    colors = ['skyblue', 'lightgreen', 'lightcoral', 'gold', 'plum']
    
    bars = plt.bar(metrics, values, color=colors, alpha=0.8)
    plt.ylabel('Score')
    plt.title('Performance Metrics Summary')
    plt.ylim(0, 1)
    
    # Add value labels on bars
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.show()
    
    # Step 10: Additional detailed analysis
    print("\n10. Additional Analysis...")
    
    # Calculate AUC
    from sklearn.metrics import auc
    roc_auc = auc(fpr, tpr)
    pr_auc = auc(recall_curve, precision_curve)
    
    print(f"ROC AUC: {roc_auc:.4f}")
    print(f"PR AUC: {pr_auc:.4f}")
    
    # Detailed confusion matrix analysis
    print(f"\nDetailed Confusion Matrix Analysis:")
    print(f"True Negatives (Crops correctly identified): {tn} out of {tn + fp} ({tn/(tn+fp)*100:.1f}%)")
    print(f"False Positives (Crops misclassified as weeds): {fp} out of {tn + fp} ({fp/(tn+fp)*100:.1f}%)")
    print(f"False Negatives (Weeds misclassified as crops): {fn} out of {fn + tp} ({fn/(fn+tp)*100:.1f}%)")
    print(f"True Positives (Weeds correctly identified): {tp} out of {fn + tp} ({tp/(fn+tp)*100:.1f}%)")
    
    # Class-wise performance
    print(f"\nClass-wise Performance:")
    print(f"Crop Class (Specificity): {specificity:.4f}")
    print(f"Weed Class (Sensitivity/Recall): {recall:.4f}")
    
    print("\n" + "=" * 60)
    print("CLASSIFICATION COMPLETED SUCCESSFULLY!")
    print("=" * 60)

if __name__ == "__main__":
    main()
