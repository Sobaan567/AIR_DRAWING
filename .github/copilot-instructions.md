# Air Drawing Application - Copilot Instructions

## Project Overview
A real-time hand gesture-based drawing application that uses computer vision (MediaPipe) and OpenCV to detect hand landmarks and track drawing, erasing, and brush size adjustment gestures.

## Technology Stack
- **Python 3.7+**
- **OpenCV**: Video capture and image processing
- **MediaPipe**: Hand detection and landmark tracking
- **NumPy**: Numerical computations

## Key Features
1. **Draw Mode**: Point index finger to draw
2. **Erase Mode**: Open palm (all fingers extended) to erase
3. **Stretch Mode**: Two fingers apart to adjust brush size
4. **Color Control**: Switch between Red, Green, Blue colors
5. **Real-time Blending**: Canvas overlaid on live video

## Project Structure
```
air_drawing/
├── air_drawing.py          # Main application
├── requirements.txt        # Python dependencies
├── README.md               # User documentation
└── .github/
    └── copilot-instructions.md  # This file
```

## Development Notes
- Gesture detection uses finger tip vs PIP (Proximal Interphalangeal) joint positions
- Canvas is stored as NumPy array for drawing operations
- Frame flipping creates mirror view for natural interaction
- Blend factor (0.3 video + 0.7 canvas) can be adjusted for preference
