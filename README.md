# Event Probability Estimator

A mobile-friendly web application that estimates event probabilities using machine learning models.

## Features

- 📱 Mobile-optimized interface
- 🤖 Multiple ML models (Neural Network, Random Forest, XGBoost)
- 📊 Real-time probability estimation
- 📈 Confidence intervals and model contributions
- 🔄 Online learning from user feedback
- 📱 Responsive design for all devices

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/probability-app.git
cd probability-app
```

2. Create a virtual environment and activate it:
```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Unix or MacOS:
source .venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the application:
```bash
streamlit run mobile_app.py
```

The app will open in your default web browser. You can access it on your mobile device by using the network URL provided by Streamlit.

## Project Structure

- `mobile_app.py`: Main application with mobile-friendly UI
- `app.py`: Original desktop version
- `calculate.py`: Probability calculation logic
- `probability_estimator.py`: ML model management
- `requirements.txt`: Project dependencies
- `models/`: Pre-trained ML models
- `data/`: Historical event data

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

A simple web application that estimates the probability of events based on user input variables.

## Setup

1. Install the required dependencies:
```
pip install -r requirements.txt
```

2. Run the application:
```
streamlit run app.py
```

## Usage

1. Enter event details in the provided fields:
   - Location
   - Time
   - Context
   - Other relevant factors

2. Click "Calculate Probability" to get an estimate.

3. The app will display:
   - Estimated probability percentage
   - Confidence level (High, Medium, or Low)

## Note

This is a demonstration application using simplified probability calculations. In a production environment, you would want to implement more sophisticated statistical models and machine learning algorithms for more accurate predictions.
