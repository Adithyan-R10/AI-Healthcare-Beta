from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing  import StandardScaler

import tensorflow as tf
from tensorflow import keras
import joblib


data=load_breast_cancer()

X=data.data
y=data.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

scaler=StandardScaler()

X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)


model = keras.Sequential([
    keras.Input(shape=(30,)),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(8, activation="relu"),
    keras.layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    X_train,
    y_train,
    epochs=20,
    validation_split=0.2
)
loss, accuracy = model.evaluate(X_test, y_test)

print(f"\nTest Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")

prediction = model.predict(X_test[:1])

print("Prediction Probability:", prediction[0][0])
print("Actual Label:", y_test[0])

predicted_class = (prediction > 0.5).astype(int)

print("Predicted Class:", predicted_class[0][0])
print("Actual Class:", y_test[0])

model.save("breast_cancer_model.keras")

joblib.dump(scaler, "scaler.pkl")
print("\nModel and scaler saved successfully!")