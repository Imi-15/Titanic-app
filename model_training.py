import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
import os

def train_and_save_model():
    """Train the Titanic survival model and save all necessary artifacts"""
    
    # Check if dataset exists
    if not os.path.exists('Titanic-Dataset.csv'):
        print("Error: Titanic-Dataset.csv not found!")
        print("Please place the dataset file in the current directory.")
        return False
    
    try:
        # Load data
        titan = pd.read_csv('Titanic-Dataset.csv')
        print("Initial DataFrame Head:")
        print(titan.head())
        
        # Display basic information and check for missing values
        print("\nInitial DataFrame Info:")
        print(titan.info())
        print("\nMissing values:\n", titan.isna().sum())
        
        # Handle missing 'Age' values by filling with the median
        titan['Age'].fillna(titan['Age'].median(), inplace=True)
        median_age = titan['Age'].median()
        
        # Handle missing 'Embarked' values by filling with the most frequent value
        titan['Embarked'].fillna(titan['Embarked'].mode()[0], inplace=True)
        
        # Drop the 'Cabin' column due to a large number of missing values
        titan.drop('Cabin', axis=1, inplace=True)
        
        # Drop irrelevant columns for modeling
        titan.drop(['PassengerId', 'Name', 'Ticket'], axis=1, inplace=True)
        
        # Convert 'Sex' and 'Embarked' into numerical format using Label Encoding
        le_sex = LabelEncoder()
        titan['Sex'] = le_sex.fit_transform(titan['Sex'])
        
        le_embarked = LabelEncoder()
        titan['Embarked'] = le_embarked.fit_transform(titan['Embarked'])
        
        print("\nDataFrame after preprocessing:")
        print(titan.head())
        
        # Define features (X) and target (y)
        X = titan.drop('Survived', axis=1)
        y = titan['Survived']
        
        # Split the data into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Initialize and train the Random Forest Classifier
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # Make predictions on the test set
        y_pred = model.predict(X_test)
        
        # Evaluate the model
        print("\nModel Evaluation:")
        print("Model Accuracy:", accuracy_score(y_test, y_pred))
        print("\nClassification Report:\n", classification_report(y_test, y_pred))
        
        # Save all artifacts
        joblib.dump(model, 'titanic_model.joblib')
        joblib.dump(le_sex, 'label_encoder_sex.joblib')
        joblib.dump(le_embarked, 'label_encoder_embarked.joblib')
        joblib.dump(median_age, 'median_age.joblib')
        joblib.dump(X.columns.tolist(), 'feature_columns.joblib')
        
        print("\nAll artifacts saved successfully!")
        print(f"Median Age: {median_age}")
        print(f"Feature Columns: {X.columns.tolist()}")
        print("\nFiles created:")
        for f in ['titanic_model.joblib', 'label_encoder_sex.joblib', 
                  'label_encoder_embarked.joblib', 'median_age.joblib', 
                  'feature_columns.joblib']:
            if os.path.exists(f):
                size = os.path.getsize(f) / 1024
                print(f"  - {f} ({size:.1f} KB)")
        
        return True
        
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    train_and_save_model()
