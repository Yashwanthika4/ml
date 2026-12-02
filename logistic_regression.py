import numpy as np
from sklearn.linear_model import LogisticRegression
X = np.array([[1], [2], [3], [4], [5], [6]])
y = np.array([0, 0, 0, 1, 1, 1])
model = LogisticRegression()
model.fit(X, y)
prediction = model.predict([[6]])
print("Predicted class:", prediction[0])
probability = model.predict_proba([[6]])
print("Prediction probability:", probability)
