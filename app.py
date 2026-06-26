from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib
import os
import sys
import traceback

app = Flask(__name__)

# Global variables to store models and encoders
model = None
le_sex = None
le_embarked = None
median_age = None
feature_columns = None

def load_artifacts():
    """Load all saved artifacts"""
    global model, le_sex, le_embarked, median_age, feature_columns
    
    try:
        # Check if model files exist
        required_files = [
            'titanic_model.joblib',
            'label_encoder_sex.joblib',
            'label_encoder_embarked.joblib',
            'median_age.joblib',
            'feature_columns.joblib'
        ]
        
        missing_files = [f for f in required_files if not os.path.exists(f)]
        if missing_files:
            print(f"Missing required files: {missing_files}")
            print("Please run model_training.py first to generate artifacts.")
            return False
        
        model = joblib.load('titanic_model.joblib')
        le_sex = joblib.load('label_encoder_sex.joblib')
        le_embarked = joblib.load('label_encoder_embarked.joblib')
        median_age = joblib.load('median_age.joblib')
        feature_columns = joblib.load('feature_columns.joblib')
        
        print("All artifacts loaded successfully!")
        print(f"Model type: {type(model)}")
        print(f"Feature columns: {feature_columns}")
        return True
        
    except Exception as e:
        print(f"Error loading artifacts: {e}")
        traceback.print_exc()
        return False

@app.route('/')
def home():
    """Serve the frontend HTML page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Endpoint for making predictions"""
    try:
        # Get data from POST request
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Validate required fields
        required_fields = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Convert to DataFrame
        df_input = pd.DataFrame([data])
        
        # Handle missing Age
        if pd.isna(df_input['Age'].iloc[0]):
            df_input['Age'] = median_age
        
        # Preprocess categorical variables
        try:
            df_input['Sex'] = le_sex.transform(df_input['Sex'])
            df_input['Embarked'] = le_embarked.transform(df_input['Embarked'])
        except ValueError as e:
            return jsonify({'error': f'Invalid value for categorical field. Use "male"/"female" for Sex and "S"/"C"/"Q" for Embarked. Error: {str(e)}'}), 400
        
        # Ensure correct feature order
        df_input = df_input[feature_columns]
        
        # Make prediction
        prediction = model.predict(df_input)
        prediction_proba = model.predict_proba(df_input)
        
        # Return results
        result = {
            'survival_prediction': int(prediction[0]),
            'survival_status': 'Survived' if int(prediction[0]) == 1 else 'Not Survived',
            'confidence': float(max(prediction_proba[0])),
            'probability_survived': float(prediction_proba[0][1]),
            'probability_not_survived': float(prediction_proba[0][0])
        }
        
        return jsonify(result), 200
        
    except Exception as e:
        error_msg = f"Prediction error: {str(e)}"
        print(error_msg)
        traceback.print_exc()
        return jsonify({'error': error_msg}), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    if model is not None:
        return jsonify({
            'status': 'healthy',
            'model_loaded': True,
            'model_type': str(type(model))
        }), 200
    else:
        return jsonify({
            'status': 'unhealthy',
            'model_loaded': False
        }), 503

@app.route('/info', methods=['GET'])
def info():
    """Get model information"""
    if model is not None:
        return jsonify({
            'feature_columns': feature_columns,
            'median_age': median_age,
            'model_type': str(type(model)),
            'n_features': len(feature_columns) if feature_columns else 0
        }), 200
    else:
        return jsonify({'error': 'Model not loaded'}), 503

if __name__ == '__main__':
    # Load artifacts before starting the server
    if load_artifacts():
        port = int(os.environ.get('PORT', 5000))
        app.run(debug=False, host='0.0.0.0', port=port)
    else:
        print("Failed to load artifacts. Exiting...")
        sys.exit(1)
