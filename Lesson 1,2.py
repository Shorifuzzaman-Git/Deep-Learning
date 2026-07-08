import numpy as np

def Segmoid(z):
    return 1/(1+np.exp(-z))

w=-1
eta=0.07
x=2
b=0
y=1
# count=0
# print(L,gradient)

while True:
    z=w*x+b
    a=Segmoid(z)
    L=(a-y)**2
    if L<1e-6:
        break
    gradient=2*(a-y)*a*(1-a)*x
    w=w-eta*gradient
    # count+=1

print("Final Weight =",w)
print("Prediction =",a)
print("Loss =",L)
print("Gradient =",gradient)






