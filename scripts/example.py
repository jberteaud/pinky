from pinky import Pinky
import numpy as np
import matplotlib.pyplot as plt
import time

t0 = time.time()
n_peaks = 3
minima = np.random.uniform(-1, 1, size=(n_peaks, 2))
sigma = np.random.uniform(0.01, 0.5, size=(n_peaks, 2))
theta = np.random.uniform(-2*np.pi, 2*np.pi, size=n_peaks)

p = Pinky()
p.Gaussian(minima=minima, sigma=sigma, theta=theta)

sampled_points = p.sample(1000, r=10)
print(time.time() - t0)

fix,ax = plt.subplots()
ax.contourf(p.P, 50, cmap=plt.cm.Spectral, extent=p.extent)
ax.plot(sampled_points[:,0], sampled_points[:,1], 'x',
            color='k', markersize=5)
plt.show()