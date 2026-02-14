# I-Care: Automated Eye Health Screening Platform

**I-Care** is a comprehensive, multi-modal web platform designed for preliminary eye health screening. It leverages Artificial Intelligence (AI) and Computer Vision techniques to provide accessible, non-invasive assessments for various ocular conditions, including retinal diseases, color vision deficiencies, and digital eye strain.

## 🚀 Key Features

### 1. 👁️ Eye Disease Detection
Automated analysis of retinal fundus images using Convolutional Neural Networks (CNNs).
- **Classes Detected:** Cataract, Diabetic Retinopathy, Glaucoma, and Normal key.
- **Technology:** Deep Learning (TensorFlow/Keras).

### 2. 🎨 Color Blindness Test
An interactive digital Ishihara test to identify color vision deficiencies.
- **Method:** Adaptive test using dynamically generated plates.
- **Classification:** Uses **Multinomial Logistic Regression** to classify vision types (Normal, Protanopia, Deuteranopia, Tritanopia).

### 3. 😴 Eye Fatigue Analysis
Real-time monitoring of user behavior and ocular symptoms to assess digital eye strain.
- **Metrics:** Blinking patterns, Screen Time, and Eye Redness.
- **Technology:** OpenCV & MediaPipe for facial landmark detection and eye tracking.

### 4. 🖼️ Color Vision Simulator
A visual tool that simulates how images appear to individuals with different types of color blindness.
- **Modes:** Protanopia (Red-blind), Deuteranopia (Green-blind), Tritanopia (Blue-blind).
- **Adjustable Severity:** Users can adjust the intensity of the simulation.

### 5. 💡 Personalized Recommendations
Provides tailored health tips and guidance based on the assessment results to help users maintain good vision health.

---

## 🛠️ Tech Stack

- **Backend:** Python (Flask)
- **Frontend:** HTML5, CSS3, JavaScript (Bootstrap 5)
- **Computer Vision:** OpenCV, MediaPipe
- **Machine Learning:** TensorFlow/Keras, Scikit-learn, NumPy, Pandas
- **Data Visualization:** Matplotlib (for reports/analytics)

---

## ⚙️ Installation & Setup

1.  **Clone the Repository**
    ```bash
    git clone https://github.com/Rahul-Zore2005/I-Care-Main.git
    cd i-care
    ```

2.  **Create a Virtual Environment**
    ```bash
    python -m venv venv
    # Windows
    venv\Scripts\activate
    # macOS/Linux
    source venv/bin/activate
    ```

3.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the Application**
    ```bash
    python app.py
    ```

5.  **Access the App**
    Open your browser and navigate to: `http://127.0.0.1:5000`

---

## 📂 Project Structure

```
i-care-main/
├── app.py                  # Main Flask application entry point
├── requirements.txt        # Python dependencies
├── templates/              # HTML templates (Jinja2)
├── static/                 # CSS, JavaScript, Images, Models
│   ├── css/
│   ├── js/
│   ├── models/             # Pre-trained AI models (.h5, .keras)
│   └── uploads/            # Temporary storage for user uploads
├── color/                  # Color blindness logic & data
├── fatigue/                # Fatigue detection scripts
└── README.md               # Project documentation
```

## 📝 License
This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing
Contributions are welcome! Please feel free to submit a Pull Request.
