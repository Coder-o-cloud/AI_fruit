# 🍎 AI Fruit Detector

An intelligent fruit detection system that combines computer vision with natural language processing to identify and describe fruits in real-time. Built with YOLOv8 for object detection and LLaMA for rich fruit descriptions.

## 🌟 Features

- **Real-time Fruit Detection**: Detects 11+ fruit types using YOLOv8
- **Smart Descriptions**: AI-powered detailed descriptions for each detected fruit
- **Multiple Input Modes**: 
  - 📷 Live camera detection
  - 🖼️ Image upload detection
- **Web Interface**: Modern, responsive web application
- **Bounding Box Visualization**: Clear visual indicators of detected fruits
- **Confidence Scoring**: Shows detection confidence percentages

## 🎯 Supported Fruits

🍎 Apple • 🍌 Banana • 🍊 Orange • 🥭 Mango • 🍇 Grapes • 🥝 Kiwi • 🍍 Pineapple • 🍉 Watermelon • 🍓 Strawberry • 🍒 Cherry • 🍋 Lemon

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Git
- Webcam (for live detection)

### Installation

1. **Clone the repository:**
```bash
git clone <your-repo-url>
cd AI_fruit
```

2. **Create a virtual environment:**
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Download and train the model (first time only):**
```bash
python train_fruit_model.py
```
This will:
- Download 8,479 fruit images (640MB)
- Fine-tune YOLOv8n for 50 epochs
- Save the trained model as `fruit_model_best.pt`

### Running the Application

#### Option 1: Web Interface (Recommended)
```bash
python app.py
```
Then open your browser to `http://127.0.0.1:5000`

#### Option 2: Command Line
```bash
python main.py [image_path]
```
Example: `python main.py test.jpg`

#### Option 3: Live Camera
```bash
python camera.py
```
Press `ESC` to exit

## 📁 Project Structure

```
AI_fruit/
├── app.py                 # Flask web application
├── main.py               # Command-line interface
├── camera.py             # Live camera detection
├── train_fruit_model.py  # Model training script
├── requirements.txt      # Python dependencies
├── .gitignore           # Git ignore rules
├── test.jpg             # Sample test image
├── yolov8n.pt           # Pre-trained YOLO model
├── fruit_model_best.pt  # Trained fruit detection model
├── models/
│   ├── yolo_detector.py    # YOLO detection wrapper
│   └── llama_describer.py  # LLaMA description generator
├── utils/
│   ├── drawing.py         # Bounding box drawing utilities
│   └── image_loader.py    # Image loading utilities
├── templates/
│   └── index.html         # Web interface
├── static/
│   ├── style.css          # Styling
│   └── script.js          # Frontend logic
├── config/
│   └── model_config.py    # Model configuration
└── dataset_fruits_detection/  # Training dataset (auto-downloaded)
```

## 🧠 How It Works

1. **Detection**: YOLOv8 processes input images to locate fruits with bounding boxes
2. **Classification**: Each detected region is classified into specific fruit types
3. **Description**: LLaMA generates detailed, natural language descriptions
4. **Visualization**: Results are displayed with annotated images and information cards

## ⚙️ Configuration

### Model Training Parameters
Edit `train_fruit_model.py` to adjust:
- `EPOCHS`: Training epochs (default: 50)
- `IMG_SIZE`: Image size (default: 640)
- `BATCH_SIZE`: Batch size (default: 16)

### Web Interface
- Port: 5000 (configurable in `app.py`)
- Host: 127.0.0.1 (localhost)

## 🛠️ Development

### Adding New Fruits
1. Add images to the dataset
2. Update class names in `train_fruit_model.py`
3. Retrain the model
4. Update the web interface fruit list

### Customizing the Interface
- Modify `templates/index.html` for layout changes
- Edit `static/style.css` for styling
- Update `static/script.js` for frontend behavior

## 📊 Performance

- **Detection Speed**: ~30-60 FPS (depending on hardware)
- **Accuracy**: ~95% on trained fruit classes
- **Model Size**: ~6MB (optimized YOLOv8n)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) for object detection
- [Hugging Face Transformers](https://github.com/huggingface/transformers) for LLaMA integration
- [Lightly AI](https://github.com/lightly-ai) for the fruit detection dataset

## 🐛 Troubleshooting

### Common Issues

**Q: "No module named 'torch'"**
A: Run `pip install torch torchvision`

**Q: Camera not working**
A: Ensure your webcam is connected and not in use by other applications

**Q: Training fails with memory error**
A: Reduce `BATCH_SIZE` in `train_fruit_model.py` to 8 or 4

**Q: Model not detecting fruits**
A: Ensure `fruit_model_best.pt` exists in the project root

### Need Help?

- Check the [Issues](https://github.com/yourusername/AI_fruit/issues) section
- Create a new issue with detailed error messages
- Include your system specifications and steps to reproduce

---

<p align="center">
  Made with 🍎 by AI Enthusiasts
</p>