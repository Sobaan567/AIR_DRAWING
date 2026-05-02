# Air Drawing Application

A real-time hand gesture-based drawing application using your webcam. Draw in the air with your hand and see it appear on your screen!

## Features

- **Draw**: Point with your index finger to draw on the canvas
- **Erase**: Open your palm (extend all fingers) to erase
- **Stretch**: Extend index and middle fingers and move them apart/together to adjust brush size
- **Color Control**: Change drawing color (Red, Green, Blue)
- **Live Preview**: See both your hand and drawings in real-time

## Requirements

- Python 3.7+
- Webcam
- Dependencies listed in `requirements.txt`

## Installation

1. Clone or download this project
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the application:
```bash
python air_drawing.py
```

### Controls

| Gesture | Action |
|---------|--------|
| Index finger pointing | Draw |
| All fingers extended (palm open) | Erase |
| Index + middle fingers apart | Increase brush size |
| Index + middle fingers close | Decrease brush size |
| **Key** | **Action** |
| `r` | Change brush color |
| `c` | Clear canvas |
| `q` | Quit application |

## How It Works

1. The application uses **MediaPipe** to detect hand landmarks in real-time
2. Hand gestures are recognized based on finger positions
3. Drawing is performed on a digital canvas overlaid on the video feed
4. The canvas is blended with the live camera feed for a seamless experience

## Tips

- Make sure you have good lighting for better hand detection
- Keep your hand within the camera frame
- Move your finger/hand smoothly for better drawing quality
- Use the stretch gesture to adjust brush size for different strokes

## Troubleshooting

- **Camera not detected**: Make sure no other application is using your webcam
- **Hand not detected**: Ensure good lighting and your hand is clearly visible
- **Lag**: Reduce window resolution or close other applications using CPU

## License

MIT License
