# AI-Based Traffic and Vehicle Monitoring System

An AI-powered computer vision application for analyzing prerecorded traffic videos, detecting and tracking vehicles, estimating vehicle speed, recognizing number plates, and identifying potential traffic signal violations through an interactive dashboard.

## Project Overview

The AI-Based Traffic and Vehicle Monitoring System is a Python-based application developed using Artificial Intelligence, Machine Learning, and Computer Vision techniques.

The application processes prerecorded traffic videos uploaded by users and extracts meaningful traffic-related information. It combines multiple computer vision functionalities into a single platform and presents the analysis results through a professional Streamlit dashboard.

The system is designed to simplify the analysis of recorded traffic footage by automating vehicle detection, tracking, counting, speed estimation, number plate recognition, and traffic signal analysis.

**Note:** This project analyzes uploaded prerecorded videos. It does not support live CCTV or real-time webcam monitoring.

## Key Features

### Vehicle Detection
Uses the YOLO object detection framework to identify vehicles appearing in uploaded traffic videos.

### Vehicle Tracking
Tracks detected vehicles across consecutive video frames and assigns identification IDs to help maintain vehicle identities.

### Vehicle Counting
Generates vehicle counts and traffic statistics from the analyzed footage.

### Vehicle Speed Estimation
Estimates vehicle speed using the implemented tracking and calibration approach.

### Number Plate Recognition
Combines number plate detection with EasyOCR to extract visible vehicle registration text.

### Traffic Signal Analysis
Analyzes visible traffic signals and identifies potential red-light violation events for further review.

### Evidence Generation
Provides visual evidence and snapshots to support the examination of potential traffic events.

### Interactive Dashboard
Uses Streamlit to display analyzed videos, vehicle statistics, charts, recognition results, and evidence in a centralized interface.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| YOLO / Ultralytics | Object detection |
| OpenCV | Video processing and image operations |
| EasyOCR | Number plate text recognition |
| Streamlit | Interactive dashboard |
| NumPy | Numerical operations |
| Pandas | Data processing and reporting |
| Computer Vision | Vehicle and traffic video analysis |

## System Workflow

The application follows a video-based processing workflow:

1. The user uploads a prerecorded traffic video.
2. The application reads the video and extracts its frames.
3. YOLO detects vehicles appearing in the frames.
4. The tracking component maintains vehicle identities across frames.
5. Vehicle detection and tracking information is used for counting and movement analysis.
6. The speed estimation component calculates approximate vehicle speeds.
7. Number plate detection and OCR extract visible registration text.
8. Traffic signal analysis identifies relevant signal conditions and potential violation events.
9. The application presents the processed results through the Streamlit dashboard.

## Project Architecture

```text
                 Prerecorded Traffic Video
                            |
                            v
                     Video Processing
                            |
                            v
                    Frame Extraction
                            |
                            v
                  YOLO Vehicle Detection
                            |
                            v
                   Vehicle Tracking
                            |
             +--------------+--------------+
             |              |              |
             v              v              v
        Vehicle Count   Speed Estimation  Number Plate
                                           Recognition
                                              |
                                              v
                                      Traffic Signal
                                         Analysis
                                              |
                                              v
                                      Evidence Generation
                                              |
                                              v
                                      Streamlit Dashboard
                                              |
                                              v
                                      Analysis Results
```

## Installation and Setup

### Prerequisites

Make sure the following are installed on your system:

- Python
- Anaconda or Miniconda (recommended)
- Visual Studio Code (recommended)
- Git

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/AI-Traffic-Monitoring-System.git
```

Navigate to the project directory:

```bash
cd AI-Traffic-Monitoring-System
```

### Step 2: Create a Conda Environment

```bash
conda create -n ai-traffic-monitoring python=3.11 -y
```

Activate the environment:

```bash
conda activate ai-traffic-monitoring
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure Model Files

Ensure that the required YOLO model weights and any other model files used by the application are available in their expected locations.

Model weights may need to be downloaded separately if they are not included in the repository. Follow the applicable model licensing and usage requirements.

### Step 5: Run the Application

```bash
python -m streamlit run app_professional_dashboard.py
```

The Streamlit application will open in your browser.

## Project Screenshots

Add genuine screenshots of your working application in the `assets` directory and display them here.

### Dashboard Overview

![Dashboard Overview](assets/dashboard.png)

### Vehicle Detection and Tracking

![Vehicle Detection](assets/vehicle_detection.png)

### Number Plate Recognition

![Number Plate Recognition](assets/number_plate_recognition.png)

### Traffic Signal Analysis

![Traffic Signal Analysis](assets/violation_evidence.png)

## Testing and Evaluation

The application was tested using multiple prerecorded traffic videos to examine the functionality of its different computer vision components.

Testing covered video processing, vehicle detection, tracking, counting, speed estimation, number plate recognition, traffic signal analysis, and dashboard output.

Most observed outputs appeared correct during testing. However, results may vary depending on video resolution, lighting, camera angle, vehicle visibility, and recording conditions.

Formal accuracy measurements would require manually verified reference data and a separate quantitative evaluation.

## Limitations

- The application supports prerecorded traffic video analysis only.
- Detection performance depends on video quality and environmental conditions.
- Vehicle tracking may be affected by overlapping or partially hidden vehicles.
- Speed values are estimates and depend on calibration accuracy.
- Number plate recognition may be affected by blur, lighting, and viewing angle.
- Potential red-light violation events require human verification.
- The system is not an officially certified traffic enforcement solution.

## Future Improvements

Possible future improvements include better camera calibration, enhanced vehicle tracking, improved number plate recognition, more robust traffic signal analysis, expanded quantitative evaluation, and additional reporting features.

## Applications

The project demonstrates potential applications in academic research, offline traffic footage analysis, vehicle movement studies, traffic data extraction, and computer vision experimentation.

## Author

**Bhawook Priyam**

BCA Final-Year Student  
Amity University Online

## License

This project is intended for academic and educational purposes. A suitable open-source license can be added after confirming the licensing requirements of the code, models, and third-party dependencies used in the project.

---

**If you find this project interesting, consider giving the repository a star!**
