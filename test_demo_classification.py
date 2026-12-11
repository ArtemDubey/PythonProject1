from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
import numpy as np

X = np.array([
    [1],
    [2],
    [3],
    [4],
    [5],
    [6],
    [7],
    [8],
    [9],
    [10]
])
y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=50)

model = DecisionTreeClassifier(max_depth=3, random_state=50).fit(X_train, y_train)
print("Точність на тестовій вибірці: ", model.score(X_test, y_test))
print("Точність на навчальній вибірці: ", model.score(X_train, y_train))

predict = model.predict([[4]])
if predict[0] == 1:
    print("Прогноз : Студент складе іспит")
else:
    print("Прогноз : Студент не складе іспит")
