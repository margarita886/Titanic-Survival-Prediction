import pandas as pd
from sklearn.ensemble import RandomForestClassifier



#load data
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)


## target? did they survive. uses clues to predict if they did
##to guess this we use clues

X = df[['Pclass','Sex']].copy()
y = df['Survived']

X['Sex']=X['Sex'].map({'male': 1, 'female': 0})

model=RandomForestClassifier()

model.fit(X,y)  #builds decision tree big flow chart based on the ppl

print("he learnt")


test_passengers = [[3,1],[1,0]]
predictions = model.predict(test_passengers)

print(f"Predictoins (0 died, 1 survived): {predictions}")