import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh_tridiagonal

N = 2000
dy = 1/N
y = np.linspace(0 , 1 ,N+1)

def mL2V(y) :
    return 100* (y-1/2)**2

V = mL2V(y)

d = (1/dy**2)+mL2V(y)[1:-1]
e = -(1/(2*dy**2)) * np.ones(len(d)-1)

E , pis = eigh_tridiagonal(d ,e)


for i in range (0 , 4) :
    plt.plot(pis.T[i])