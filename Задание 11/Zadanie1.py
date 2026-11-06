import pandas as pd
from sklearn.linear_model import LinearRegression
data = pd.read_excel('test.xlsx')
df = pd.DataFrame(data)
X = pd.DataFrame(data.drop(['id', 'Y'], axis=1)) 
y = pd.DataFrame(data.drop(['id', 'X'], axis = 1))
reg = LinearRegression().fit(X,y)
print('Выборочное среднее = ', reg.predict(X).mean())
print('Значение коэффицента', reg.intercept_)
print('Точность модели', reg.coef_)
