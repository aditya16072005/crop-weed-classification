# Crop and Weed Classification

A deep learning project for classifying crops and weeds using Convolutional Neural Networks (CNN) with TensorFlow/Keras.

## 🎯 Project Overview

This project implements a binary classification system to distinguish between crops and weeds using computer vision and deep learning techniques. The model uses a CNN architecture optimized for image classification tasks.

## 📁 Project Structure

```
weeds&crop/
├── data/                    # Dataset directory
│   ├── Crop/               # Crop images
│   └── weeds/              # Weed images
├── run_crop_classification.py  # Main classification script
├── crop_local.ipynb        # Jupyter notebook version
├── train/                  # Training data (auto-generated)
├── test/                   # Test data (auto-generated)
└── README.md              # This file
```

## 🚀 Features

- **Automatic Data Splitting**: Automatically splits data into training (80%) and testing (20%) sets
- **Data Augmentation**: Implements rotation, flipping, brightness adjustment, and zoom for better generalization
- **CNN Architecture**: Deep convolutional neural network with batch normalization and dropout
- **Comprehensive Evaluation**: ROC curves, precision-recall curves, confusion matrices, and threshold analysis
- **Visualization**: Multiple plots for model performance analysis
- **Optimal Threshold Selection**: Uses G-mean optimization for balanced performance

## 📊 Model Performance

The model achieves:
- **Accuracy**: ~83%
- **Precision**: ~90%
- **Recall**: ~85%
- **F1-Score**: ~87%
- **ROC AUC**: ~90%

## 🛠️ Installation

1. **Clone the repository**:
   ```bash
   git clone <your-repo-url>
   cd weeds&crop
   ```

2. **Install dependencies**:
   ```bash
   pip install tensorflow scikit-learn matplotlib numpy
   ```

3. **Prepare your data**:
   - Place crop images in `data/Crop/`
   - Place weed images in `data/weeds/`

## 🎮 Usage

### Running the Script

```bash
python run_crop_classification.py
```

### What the Script Does

1. **Data Preparation**: Splits data into train/test sets
2. **Model Creation**: Builds CNN architecture
3. **Training**: Trains for 10 epochs with data augmentation
4. **Evaluation**: Generates comprehensive performance metrics
5. **Visualization**: Creates 6 detailed plots:
   - ROC Curve
   - Precision-Recall Curve
   - Confusion Matrix
   - Threshold Analysis
   - Prediction Distribution
   - Performance Metrics Summary

## 📈 Visualization Outputs

The script generates:
- **Training Progress**: Accuracy and loss plots
- **ROC Curve**: Model discrimination ability
- **Precision-Recall Curve**: Performance on imbalanced data
- **Confusion Matrix**: Detailed classification results
- **Threshold Analysis**: How different thresholds affect metrics
- **Prediction Distribution**: Probability distributions by class
- **Performance Summary**: Bar chart of all metrics

## 🔧 Model Architecture

```
Input (256x256x3)
├── Conv2D(32) + BatchNorm + MaxPool
├── Conv2D(64) + BatchNorm + MaxPool
├── Conv2D(128) + BatchNorm + MaxPool
├── Flatten
├── Dense(128) + Dropout(0.3)
├── Dense(64) + Dropout(0.3)
└── Dense(1, sigmoid)
```

## 📝 Key Features

- **Binary Classification**: Crop (0) vs Weed (1)
- **Image Size**: 256x256 pixels
- **Batch Size**: 32
- **Optimizer**: Adam with learning rate 0.0001
- **Loss Function**: Binary Crossentropy
- **Data Augmentation**: Rotation, flipping, brightness, zoom

## 🎯 Performance Optimization

- **Optimal Threshold**: Uses G-mean to find best classification threshold
- **Class Balance**: Handles imbalanced dataset effectively
- **Overfitting Prevention**: Dropout layers and data augmentation
- **Batch Normalization**: Stabilizes training and improves convergence

## 📊 Results Interpretation

- **True Negatives**: Crops correctly identified
- **False Positives**: Crops misclassified as weeds
- **False Negatives**: Weeds misclassified as crops
- **True Positives**: Weeds correctly identified
- <img width="1200" height="400" alt="new_Figure_1" src="https://github.com/user-attachments/assets/f9fecdd4-6991-4152-98c7-4b728447b904" />
<img width="1476" height="723" alt="new_Figure_2" src="https://github.com/user-attachments/assets/123c072b-f17a-454d-8912-52730e15b0aa" />



## 🔄 Future Improvements

- [ ] Transfer learning with pre-trained models
- [ ] Multi-class classification for specific crop/weed types
- [ ] Real-time inference capabilities
- [ ] Mobile deployment optimization
- [ ] Additional data augmentation techniques

## 📄 License

This project is open source and available under the MIT License.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📞 Contact

For questions or support, please open an issue in the repository.
