import numpy as np
import matplotlib.pyplot as plt
from vpython import rate, gcurve, graph, canvas, color

m = 1
h_bar = 1
xmin = -6.5
xmax = 6.5
N = 1000

x = np.linspace(xmin , xmax , N+1)
dx = x[1] - x[0]
p = 40
V0 = 1000
sigma = 0.15
x0 = 2
V = 0*x

for i in range (len(V)):
    if x[i] > 0 and x[i] < 1 :
        V[i] = V0
#plt.plot(x , V)


Psi0 = np.exp(-(x[1:-1] + x0)**2/sigma**2)* np.exp(1j*p*(x[1:-1]+x0))
normal = np.sum((np.abs(Psi0)**2)*dx)
Psi0 = Psi0/np.sqrt(normal)

#plt.plot(x[1:-1] , np.abs(Psi0))


H = ((h_bar**2)/(m*dx**2)) * (np.diag(np.ones(N-1))) + V[1:-1]*np.diag(np.ones(N-1))+(((-h_bar)**2)/(m*dx**2))*np.diag(np.ones(N-2),1)+ (-h_bar**2/(2*m*dx**2))*np.diag(np.ones(N-2),-1)
E , psi = np.linalg.eigh(H)
psi = psi.T
normal = np.sum((np.abs(psi[0])**2)*dx)
psi = psi / (np.sqrt(normal))

scene = canvas()
g1 = graph(xtitle="x", ytitle="V(x0.003)", width=1750, height=1250 , ymax = 4 , ymin = -3 )
f1 = gcurve(color=color.blue, label='|Psi| (Magnitude)')
f_real = gcurve(color=color.green, label='Real(Psi)')
f_imag = gcurve(color=color.orange, label='Imag(Psi)')
fV = gcurve(color=color.red, label='Potential V(x)')

for i in range(len(V)):
    fV.plot(x[i], 0.003 * V[i])

c = 0 * Psi0
for i in range(len(c)):
    c[i] = np.sum(np.conj(psi[i]) * Psi0 * dx)

t = 0
dt = 0.001
while t < 1:
    rate(20)
    Psi = 0 * psi[0]
    fdata = []
    fdata_imag = []
    fdata_real = []
    for i in range(len(c)):
        Psi = Psi + c[i] * psi[i] * np.exp(-1j * E[i] * t / h_bar)
    for i in range(len(Psi)):
        fdata = fdata + [[x[i], np.abs(Psi[i])]]
        fdata_real = fdata_real + [[x[i] , np.real(Psi[i])]]
        fdata_imag = fdata_imag + [[x[i] , np.imag(Psi[i])]]
    f1.data = fdata
    f_real.data = fdata_real
    f_imag.data = fdata_imag
    t = t + dt
