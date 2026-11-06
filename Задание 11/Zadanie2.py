import pandas as pd
from sklearn.linear_model import LinearRegression
DATA = pd.read_csv("candy-data.csv", delimiter=',', index_col='competitorname')
train_data = DATA.drop(['Skittles wildberry', 'Smarties candy'])
X = pd.DataFrame(train_data.drop(['winpercent', 'Y'], axis=1))
y = pd.DataFrame(train_data['winpercent'])
reg = LinearRegression().fit(X, y)
Skittles = DATA.loc['Skittles wildberry',:].to_frame().T
Smarties_candy = DATA.loc['Smarties candy',:].to_frame().T
print('Предсказанное значение для Skittles wildberry =  ',reg.predict(Skittles.drop(['winpercent', 'Y'], axis=1)))
print('Предсказанное значение для Smarties candy =  ',reg.predict(Smarties_candy.drop(['winpercent', 'Y'], axis=1)))
