# Poker Hand Detector

A real-time computer vision application that detects physical playing cards from a webcam feed using a custom-trained YOLO model and automatically classifies 5-card poker hands.

## Demo

![Poker Hand Detector Demo](assets/demo.jpg)

*Real-time detection of playing cards and classification of a **Full House** hand (`Your Hand: Full House`).*

---

## Objective

The objective of this project is to build an automated, real-time poker hand recognition system capable of:

1. Identifying individual playing cards (rank and suit across a standard 52-card deck) from live video frames.
2. Filtering and deduplicating detected cards into a valid 5-card hand.
3. Accurately evaluating and displaying the highest-ranking poker hand on the live video stream.

---

## Methodology

The system follows a two-stage pipeline separating **deep-learning card detection** (`Poker-Hand-Detector.py`) from **rule-based poker hand evaluation** (`PokerHandFunction.py`):

### 1. Real-Time Playing Card Detection (`Poker-Hand-Detector.py`)
- **Video Capture:** Captures live video frames via OpenCV (`cv2.VideoCapture(1)`) configured at `1280 × 720` resolution.
- **Object Detection:** Loads pre-trained custom YOLO weights (`playingCards.pt`) using the `ultralytics` library and runs streaming inference (`model(img, stream=True)`) over each frame across **52 card classes** (`2`–`10`, `J`, `Q`, `K`, `A` across Clubs `C`, Diamonds `D`, Hearts `H`, and Spades `S`).
- **Visualization & Filtering:**
  - Extracts bounding box coordinates (`xyxy`), confidence scores, and predicted class indices.
  - Renders corner bounding boxes (`cvzone.cornerRect`) and card labels with confidence scores (`cvzone.putTextRect`) onto the frame.
  - Retains predictions with confidence `> 0.5` and deduplicates detected cards (`list(set(hand))`) to avoid counting duplicate detections of the same card.
- **Hand Trigger:** When exactly `5` unique cards are detected in the frame, the card list is passed to `PokerHandFunction.findPokerHand(hand)` and the resulting hand name is overlaid onto the display window.

### 2. Poker Hand Classification (`PokerHandFunction.py`)
- **Card Parsing:** Splits each card string (e.g., `"10H"`, `"AS"`) into its suit and numeric rank (`2`–`10`, `J = 11`, `Q = 12`, `K = 13`, `A = 14`).
- **Rule-Based Evaluation:** Evaluates sorted ranks, suit uniformity, and unique rank counts to score all candidate hand combinations (`possibleRanks`) across the 10 standard poker hand ranks:
  - **10 — Royal Flush:** All 5 cards share the same suit and contain `10, J, Q, K, A`.
  - **9 — Straight Flush:** All 5 cards share the same suit and form a consecutive rank sequence.
  - **8 — Four of a Kind:** Two unique ranks where one appears 4 times.
  - **7 — Full House:** Two unique ranks where one appears 3 times (and the other 2 times).
  - **6 — Flush:** All 5 cards share the same suit.
  - **5 — Straight:** Five consecutive ranks regardless of suit.
  - **4 — Three of a Kind:** Three unique ranks where one appears 3 times.
  - **3 — Two Pair:** Three unique ranks containing pairs.
  - **2 — Pair:** Four unique ranks (one rank appears twice).
  - **1 — High Card:** Default fallback when no higher combination is formed.
- **Precedence Resolution:** Returns the highest valid rank (`max(possibleRanks)`) mapped to its human-readable hand name.

---

## Key Outcomes

- **End-to-End Real-Time Detection & Classification:** Combines custom YOLO object detection (`playingCards.pt`) with live OpenCV/CVZone rendering to detect cards and classify poker hands directly on a webcam stream.
- **Full 52-Card Deck Coverage:** Recognizes all standard ranks and suits (`10C`–`QS`) and handles both 2-character (`KH`, `2D`) and 3-character (`10C`, `10H`) card codes cleanly.
- **Complete 10-Tier Poker Hand Support:** Accurately classifies every standard 5-card poker hand from *High Card* to *Royal Flush*, verified against built-in test cases in `PokerHandFunction.py`.
- **Confidence-Gated Deduplication:** Suppresses low-confidence predictions (`conf <= 0.5`) and removes duplicate card detections before triggering hand evaluation.
- **Modular Architecture:** Decouples computer vision inference (`Poker-Hand-Detector.py`) from hand-ranking logic (`PokerHandFunction.py`), allowing the hand evaluator to be imported or tested independently.

---

## Repository Structure

```text
.
├── assets/
│   └── demo.jpg             # Sample output screenshot ("Your Hand: Full House")
├── Poker-Hand-Detector.py   # Live webcam capture, YOLO inference, and UI overlay
├── PokerHandFunction.py     # Rule-based 5-card poker hand classifier & test cases
├── playingCards.pt          # Trained YOLO model weights for 52 playing card classes
└── README.md                # Project documentation
```

---

## Getting Started

### Prerequisites
Install the Python packages imported by the project:
```bash
pip install ultralytics opencv-python cvzone
```

### Run the Live Detector
```bash
python Poker-Hand-Detector.py
```
> **Note:** `Poker-Hand-Detector.py` uses camera index `1` (`cv2.VideoCapture(1)`). If you are using your built-in default webcam, change it to `cv2.VideoCapture(0)`.

### Run the Hand Evaluator Tests
```bash
python PokerHandFunction.py
```
