import json
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
X,y=load_digits(return_X_y=True)
a,b,c,d=train_test_split(X/16,y,stratify=y,random_state=42,test_size=.2)
model=LogisticRegression(max_iter=1000).fit(a,c)
print(len(d),model.score(b,d))
with open('model.js','w') as f:
    f.write('const model='+json.dumps([model.coef_.tolist(),model.intercept_.tolist()]))
