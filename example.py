"""Demo script for Echo State Network"""

import numpy as np
import matplotlib.pyplot as plt
from ESN import ESN


# Load data
data = np.concatenate([np.zeros(500), np.ones(500), np.zeros(500)]).reshape(-1, 1)

predictlen = 100
inputData = data[300:1300]
targetData = data[100:1100]

washout = 200

trlen = 1000
tslen = 1000

# Prepare training and test data
trX = inputData
prX = inputData

# Remove initial points from target (account for washout)
trY = targetData
prY = targetData

# Create and train ESN
esn = ESN(50, leakRate=0.3, spectralRadius=1.5, regularization=1e-8, biasScaling=0.1)

for i in range(10):
    esn.run_onestep(np.ones(1).reshape(-1, 1))  # One timestep running test

esn.train(trX, trY, washout)

# Make predictions
output = esn.predict(prX, prY)

# Plot internal states
plt.figure()
internalstates = esn.traininternalState
for i in range(50):
    plt.plot(range(len(internalstates[:, i])), internalstates[:, i], label=f'State {i+1}')
plt.title('Internal states of the reservoir')
plt.xlabel('t')
plt.legend()
plt.show()

# Calculate error (Mean Squared Error)
error = np.mean((output[washout:,:].flatten() - prY[washout:,:].flatten()) ** 2)
print(f'Test error: {error:g}')

# Plot comparison
plt.figure()
plt.plot(range(len(prX)), prX, 'b', label='Input')
plt.plot(range(len(prY)), prY, 'k', label='Target')
plt.plot(range(len(output)), output.flatten(), '--r', label='Output')
plt.legend()
plt.title('Comparison between target and output')
plt.xlabel('t')
plt.ylim(-0.5, 1.5)
plt.show()
