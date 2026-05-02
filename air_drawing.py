"""
JARVIS AIR DRAWING
==================
Uses MediaPipe Hands for pixel-perfect index-finger tracking.
Gesture map:
  ☞  Index only          → DRAW
  ✌  Index + Middle      → PAUSE  (reposition without drawing)
  ✋  4-5 fingers          → ERASE
  ✊  Fist                → CLEAR CONFIRM (hold 1 s)

Run:
    pip install opencv-python mediapipe numpy
    python jarvis_air_draw.py
"""

import cv2
import numpy as np
import mediapipe as mp
import time
import math
from collections import deque

# ─────────────── CONFIG ──────────────────────────────────────────────────────
WIDTH, HEIGHT   = 1280, 720
BRUSH_COLORS    = [
    (0, 255, 200),    # cyan
    (255, 80,  0),    # orange
    (180, 0,  255),   # violet
    (0,  255,  80),   # green
    (255, 255,  0),   # yellow
]
BRUSH_SIZE      = 4
ERASE_SIZE      = 50
GLOW_LAYERS     = 4           # number of glow blur passes
TRAIL_LEN       = 40          # motion trail length
FIST_HOLD_SEC   = 1.0         # seconds to hold fist → clear canvas
DETECTION_CONF  = 0.75
TRACKING_CONF   = 0.75

# HUD palette
HUD_CYAN   = (0, 255, 200)
HUD_DIM    = (0, 120, 90)
HUD_ORANGE = (0, 140, 255)
HUD_WHITE  = (200, 230, 255)
HUD_GRID   = (0, 60, 50)
SCAN_COLOR = (0, 255, 180)

# ─────────────── MEDIAPIPE SETUP ─────────────────────────────────────────────
mp_hands    = mp.solutions.hands
mp_drawing  = mp.solutions.drawing_utils

# ─────────────── DRAWING UTILS ───────────────────────────────────────────────
def glow_line(canvas, p1, p2, color, thickness):
    """Draw a line with additive glow layers."""
    for i in range(GLOW_LAYERS, 0, -1):
        alpha  = 0.15 * i
        t      = thickness + (GLOW_LAYERS - i) * 3
        col    = tuple(min(255, int(c * alpha + c * 0.3)) for c in color)
        cv2.line(canvas, p1, p2, col, t, cv2.LINE_AA)
    cv2.line(canvas, p1, p2, color, thickness, cv2.LINE_AA)

def glow_circle(img, center, radius, color, thickness=-1):
    for i in range(GLOW_LAYERS, 0, -1):
        r   = radius + (GLOW_LAYERS - i) * 3
        col = tuple(min(255, int(c * 0.2 * i)) for c in color)
        cv2.circle(img, center, r, col, 2, cv2.LINE_AA)
    cv2.circle(img, center, radius, color, thickness, cv2.LINE_AA)

def draw_hud_grid(frame, spacing=60):
    """Perspective-style HUD grid lines."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    for x in range(0, w, spacing):
        cv2.line(overlay, (x, 0), (x, h), HUD_GRID, 1)
    for y in range(0, h, spacing):
        cv2.line(overlay, (0, y), (w, y), HUD_GRID, 1)
    cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

def draw_corner_brackets(frame, x, y, w, h, color, size=20, thick=2):
    """Draw corner brackets around a region."""
    pts = [(x,y),(x+w,y),(x,y+h),(x+w,y+h)]
    dirs = [(1,1),(-1,1),(1,-1),(-1,-1)]
    for (px,py),(dx,dy) in zip(pts,dirs):
        cv2.line(frame,(px,py),(px+dx*size,py),color,thick,cv2.LINE_AA)
        cv2.line(frame,(px,py),(px,py+dy*size),color,thick,cv2.LINE_AA)

def draw_hex_ring(frame, cx, cy, radius, color, n=6):
    """Draw a hexagonal ring."""
    pts = []
    for i in range(n):
        a = math.radians(60 * i - 30)
        pts.append((int(cx + radius * math.cos(a)),
                    int(cy + radius * math.sin(a))))
    for i in range(n):
        cv2.line(frame, pts[i], pts[(i+1)%n], color, 1, cv2.LINE_AA)

def draw_scanline(frame, y, color, alpha=0.4):
    overlay = frame.copy()
    cv2.line(overlay, (0, y), (frame.shape[1], y), color, 2)
    cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)

def arc(frame, cx, cy, r, start_deg, end_deg, color, thick=2):
    cv2.ellipse(frame, (cx,cy), (r,r), 0, start_deg, end_deg, color, thick, cv2.LINE_AA)

# ─────────────── GESTURE CLASSIFICATION ─────────────────────────────────────
def classify_gesture(hand_landmarks, handedness_label):
    """
    Returns one of: 'draw', 'pause', 'erase', 'fist'
    Uses finger-tip vs PIP joint comparison for reliable up/down detection.
    """
    lm = hand_landmarks.landmark

    # Tip and PIP landmark indices
    finger_tips = [8, 12, 16, 20]   # index, middle, ring, pinky
    finger_pips = [6, 10, 14, 18]

    # Thumb: compare tip x to IP x (mirror for left hand)
    thumb_up = False
    if handedness_label == "Right":
        thumb_up = lm[4].x < lm[3].x
    else:
        thumb_up = lm[4].x > lm[3].x

    fingers_up = [lm[tip].y < lm[pip].y
                  for tip, pip in zip(finger_tips, finger_pips)]

    total = sum(fingers_up)

    # Classification
    if total == 0:
        return "fist"
    elif total == 1 and fingers_up[0]:        # only index
        return "draw"
    elif total == 2 and fingers_up[0] and fingers_up[1]:  # index+middle
        return "pause"
    elif total >= 3:
        return "erase"
    else:
        return "pause"

# ─────────────── INDEX FINGERTIP ─────────────────────────────────────────────
def get_index_tip(hand_landmarks, w, h):
    lm = hand_landmarks.landmark[8]
    return (int(lm.x * w), int(lm.y * h))

# ─────────────── MAIN ────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 60)

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Two-layer canvas: glow layer (float) + hard layer (uint8)
    paint_layer = np.zeros((H, W, 3), dtype=np.uint8)   # permanent strokes
    glow_layer  = np.zeros((H, W, 3), dtype=np.float32) # fading glow

    brush_color = list(BRUSH_COLORS[0])
    brush_size  = BRUSH_SIZE
    erase_size  = ERASE_SIZE
    color_idx   = 0

    prev_point    = None
    gesture_hist  = deque(maxlen=8)
    trail         = deque(maxlen=TRAIL_LEN)
    fist_start    = None
    scan_y        = 0
    frame_n       = 0
    mode          = "DETECTING"

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=DETECTION_CONF,
        min_tracking_confidence=TRACKING_CONF,
    )

    print("\n+======================================+")
    print("|        J.A.R.V.I.S  AIR DRAW         |")
    print("+======================================+")
    print("|  Index only      -> DRAW             |")
    print("|  Index+Middle    -> PAUSE            |")
    print("|  3-5 fingers     -> ERASE            |")
    print("|  Fist (hold 1s)  -> CLEAR            |")
    print("+======================================+")
    print("|  r = color  s = save  q = quit       |")
    print("+======================================+\n")

    while True:
        ret, frame = cap.read()
        if not ret: break

        frame_n += 1
        frame = cv2.flip(frame, 1)

        # ── Darken camera feed for JARVIS feel ───────────────────
        frame = (frame * 0.45).astype(np.uint8)

        # ── Cyan tint ─────────────────────────────────────────────
        tint = np.zeros_like(frame)
        tint[:,:,1] = 18   # green channel
        tint[:,:,0] = 10   # blue channel
        frame = cv2.add(frame, tint)

        # ── HUD grid ──────────────────────────────────────────────
        draw_hud_grid(frame, spacing=80)

        # ── Scanline animation ────────────────────────────────────
        scan_y = (scan_y + 3) % H
        draw_scanline(frame, scan_y, SCAN_COLOR, alpha=0.15)

        # ── MediaPipe ─────────────────────────────────────────────
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)

        hand_pos   = None
        raw_gesture = None
        hand_label  = "Right"

        if res.multi_hand_landmarks:
            hl = res.multi_hand_landmarks[0]
            if res.multi_handedness:
                hand_label = res.multi_handedness[0].classification[0].label

            raw_gesture = classify_gesture(hl, hand_label)
            hand_pos    = get_index_tip(hl, W, H)

            # Draw skeleton in dim cyan
            mp_drawing.draw_landmarks(
                frame, hl, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0,180,140), thickness=1, circle_radius=2),
                mp_drawing.DrawingSpec(color=(0,100,80),  thickness=1),
            )

        # ── Gesture smoothing ─────────────────────────────────────
        if raw_gesture:
            gesture_hist.append(raw_gesture)

        stable = "detecting"
        if gesture_hist:
            gc = {}
            for g in gesture_hist: gc[g] = gc.get(g,0)+1
            stable = max(gc, key=gc.get)

        # Map to display mode
        MODE_MAP = {
            "draw":      "DRAW",
            "pause":     "PAUSE",
            "erase":     "ERASE",
            "fist":      "FIST",
            "detecting": "DETECTING",
        }
        new_mode = MODE_MAP.get(stable, "DETECTING")
        if new_mode != mode:
            prev_point = None
        mode = new_mode

        # ── Fist hold → clear ─────────────────────────────────────
        if mode == "FIST":
            if fist_start is None:
                fist_start = time.time()
            elif time.time() - fist_start >= FIST_HOLD_SEC:
                paint_layer[:] = 0
                glow_layer[:]  = 0
                prev_point = None
                fist_start = None
                print("Canvas cleared!")
        else:
            fist_start = None

        # ── Actions ───────────────────────────────────────────────
        if hand_pos:
            pt = hand_pos
            trail.append(pt)

            if mode == "DRAW":
                if prev_point is not None:
                    # Permanent stroke
                    glow_line(paint_layer, prev_point, pt,
                              tuple(brush_color), brush_size)
                    # Add to glow layer (brighter, fades each frame)
                    cv2.line(glow_layer, prev_point, pt,
                             tuple(min(1.0, c/255*2) for c in brush_color),
                             brush_size + 4, cv2.LINE_AA)
                prev_point = pt

            elif mode == "ERASE":
                cv2.circle(paint_layer, pt, erase_size, (0,0,0), -1)
                cv2.circle(glow_layer,  pt, erase_size, (0,0,0), -1)
                prev_point = None

            elif mode in ("PAUSE","FIST","DETECTING"):
                prev_point = None
        else:
            trail.clear()
            prev_point = None

        # ── Fade glow layer each frame ────────────────────────────
        glow_layer *= 0.88
        glow_u8 = np.clip(glow_layer * 255, 0, 255).astype(np.uint8)
        blurred_glow = cv2.GaussianBlur(glow_u8, (21, 21), 0)

        # ── Composite: frame + paint + glow ──────────────────────
        out = frame.copy()

        # Add paint layer (additive blend where paint exists)
        paint_mask = cv2.cvtColor(paint_layer, cv2.COLOR_BGR2GRAY)
        _, pm = cv2.threshold(paint_mask, 5, 255, cv2.THRESH_BINARY)
        pm3 = cv2.cvtColor(pm, cv2.COLOR_GRAY2BGR).astype(np.float32) / 255
        out = (out.astype(np.float32) * (1 - pm3 * 0.5) +
               paint_layer.astype(np.float32) * pm3).astype(np.uint8)

        # Additive glow on top
        out = cv2.add(out, blurred_glow)

        # ── Motion trail ──────────────────────────────────────────
        if len(trail) > 1:
            pts = list(trail)
            for i in range(1, len(pts)):
                alpha = i / len(pts)
                col   = tuple(int(c * alpha * 0.6) for c in brush_color)
                r     = max(1, int(brush_size * 0.5 * alpha))
                cv2.circle(out, pts[i], r, col, -1, cv2.LINE_AA)

        # ── Cursor ────────────────────────────────────────────────
        if hand_pos:
            pt = hand_pos
            if mode == "DRAW":
                glow_circle(out, pt, brush_size + 2, tuple(brush_color), 2)
                cv2.circle(out, pt, 3, HUD_WHITE, -1, cv2.LINE_AA)
                draw_hex_ring(out, pt[0], pt[1], 18, tuple(brush_color))
            elif mode == "ERASE":
                cv2.circle(out, pt, erase_size, HUD_ORANGE, 2, cv2.LINE_AA)
                arc(out, pt[0], pt[1], erase_size+6, -frame_n*4, -frame_n*4+270,
                    HUD_ORANGE, 2)
                cv2.putText(out, "ERASE", (pt[0]+erase_size+5, pt[1]+5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, HUD_ORANGE, 1, cv2.LINE_AA)
            elif mode == "PAUSE":
                cv2.circle(out, pt, 12, HUD_CYAN, 2, cv2.LINE_AA)
                cv2.line(out, (pt[0]-8,pt[1]),(pt[0]+8,pt[1]), HUD_CYAN, 1, cv2.LINE_AA)
                cv2.line(out, (pt[0],pt[1]-8),(pt[0],pt[1]+8), HUD_CYAN, 1, cv2.LINE_AA)
            elif mode == "FIST" and fist_start is not None:
                pct = min(1.0, (time.time()-fist_start)/FIST_HOLD_SEC)
                angle = int(360 * pct)
                arc(out, pt[0], pt[1], 25, -90, -90+angle, (0,0,220), 3)
                cv2.putText(out,"CLEARING",(pt[0]+30,pt[1]),
                            cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,80,255),1,cv2.LINE_AA)

        # ── HUD: top bar ──────────────────────────────────────────
        bar_h = 56
        bar   = out[:bar_h].copy()
        cv2.rectangle(bar,(0,0),(W,bar_h),(0,0,0),-1)
        out[:bar_h] = cv2.addWeighted(out[:bar_h], 0.2, bar, 0.8, 0)

        # Top line
        cv2.line(out,(0,bar_h),(W,bar_h), HUD_CYAN, 1, cv2.LINE_AA)

        # Mode text with color
        MODE_COLORS_HUD = {
            "DRAW":      HUD_CYAN,
            "PAUSE":     (0, 200, 200),
            "ERASE":     HUD_ORANGE,
            "FIST":      (0, 80, 220),
            "DETECTING": HUD_DIM,
        }
        mc = MODE_COLORS_HUD.get(mode, HUD_DIM)
        cv2.putText(out, f"// MODE: {mode}", (16, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, mc, 2, cv2.LINE_AA)

        # Color swatch
        for i, c in enumerate(BRUSH_COLORS):
            sx = W - 220 + i * 38
            sy = 12
            cv2.rectangle(out,(sx,sy),(sx+28,sy+28),c,-1)
            if i == color_idx:
                cv2.rectangle(out,(sx-2,sy-2),(sx+30,sy+30),HUD_WHITE,2)

        # Brush size indicator
        cv2.putText(out, f"SZ:{brush_size}", (W-65, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, HUD_WHITE, 1, cv2.LINE_AA)

        # ── HUD: bottom bar ───────────────────────────────────────
        bby = H - 36
        cv2.line(out,(0,bby),(W,bby), HUD_DIM, 1, cv2.LINE_AA)
        bottom_bar = out[bby:].copy()
        cv2.rectangle(bottom_bar,(0,0),(W,36),(0,0,0),-1)
        out[bby:] = cv2.addWeighted(out[bby:], 0.15, bottom_bar, 0.85, 0)
        cv2.putText(out, "J.A.R.V.I.S  v2.0  |  INDEX->DRAW  |  2-FINGERS->PAUSE  |  3+->ERASE  |  FIST(1s)->CLEAR  |  r=color  s=save  q=quit",
                    (12, H-12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, HUD_DIM, 1, cv2.LINE_AA)

        # ── Corner brackets (scanning feel) ──────────────────────
        draw_corner_brackets(out, 10, bar_h+10, W-20, H-bar_h-50, HUD_DIM, size=25)

        # ── Rotating arc accent (top-right) ───────────────────────
        arc(out, W-50, 30, 18, frame_n*3,      frame_n*3+200,   HUD_CYAN, 2)
        arc(out, W-50, 30, 12, -frame_n*5,    -frame_n*5+150,   HUD_DIM,  1)

        cv2.imshow("J.A.R.V.I.S - Air Drawing", out)

        # ── Keys ──────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            color_idx  = (color_idx + 1) % len(BRUSH_COLORS)
            brush_color = list(BRUSH_COLORS[color_idx])
            print(f"Color: {color_idx+1}")
        elif key in (ord('+'), ord('=')):
            brush_size = min(40, brush_size + 1)
            erase_size = min(100, erase_size + 5)
        elif key in (ord('-'), ord('_')):
            brush_size = max(2, brush_size - 1)
            erase_size = max(20, erase_size - 5)
        elif key == ord('s'):
            ts   = int(time.time())
            name = f"jarvis_drawing_{ts}.png"
            # Save white-bg version
            save_img = np.full((H,W,3),255,dtype=np.uint8)
            pm2 = cv2.cvtColor(
                cv2.cvtColor(paint_layer,cv2.COLOR_BGR2GRAY),
                cv2.COLOR_GRAY2BGR).astype(np.float32)/255
            save_img = np.clip(
                save_img*(1-pm2) + paint_layer*pm2, 0, 255
            ).astype(np.uint8)
            cv2.imwrite(name, save_img)
            print(f"Saved: {name}")

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print("JARVIS offline.")

if __name__ == "__main__":
    main()