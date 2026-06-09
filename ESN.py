import numpy as np
from scipy import sparse
from scipy.linalg import inv, pinv


class ESN:
    """Echo State Network"""
    
    def __init__(self, Nr, **kwargs):
        """
        Constructor
        
        Args:
            Nr: reservoir's size
            
        Optional kwargs:
            leakRate: leakage rate
            spectralRadius: spectral radius
            inputScaling: input weights scale
            biasScaling: bias weights scale
            regularization: regularization parameter
            connectivity: reservoir connectivity
        """
        
        self.Nr = Nr
        self.alpha = 1  # leak rate
        self.rho = 0.9  # spectral radius
        self.dt = 0.1  # time constant
        self.inputScaling = 1
        self.biasScaling = 1
        self.lambda_ = 1  # regularization parameter
        self.connectivity = 1
        self.inputDim = 1
        self.initialState = np.zeros((Nr, 1))
        
        # Process optional arguments
        param_map = {
            'leakRate': 'alpha',
            'spectralRadius': 'rho',
            'inputScaling': 'inputScaling',
            'biasScaling': 'biasScaling',
            'regularization': 'lambda_',
            'connectivity': 'connectivity',
            'inputDimension': 'inputDim',
            'dt': 'dt',
        }
        
        for key, value in kwargs.items():
            if key in param_map:
                setattr(self, param_map[key], value)
            else:
                raise ValueError(f'The option "{key}" does not exist')

        # Initialize weight matrices
        self.Win = self.inputScaling * (np.random.rand(self.Nr, self.inputDim) * 2 - 1)
        self.Wb = self.biasScaling * (np.random.rand(self.Nr, 1) * 2 - 1)
        
        # Create sparse random reservoir weights
        self.Wr = sparse.rand(self.Nr, self.Nr, density=self.connectivity)
        self.Wr.data = self.Wr.data * 2 - 1
        
        # Scale by spectral radius
        eigenvalues = np.linalg.eigvals(self.Wr.toarray())
        self.Wr = self.Wr * (self.rho / np.max(np.abs(eigenvalues)))


        self.Wout = None
        self.internalState = None
        self.traininternalState = None
        self.predictinternalState = None
    
    def train(self, trX, trY, washout):
        """
        Trains the network on input X given target Y.
        
        Args:
            trX: Training input. A 2D array of size (sequenceLength, sequenceDimension)
                Use rough data before washout.
            trY: Training output target. Use rough data before washout.
            washout: number of initial timesteps not to collect.
            
        Returns:
            y: trained output
        """
        
        trainLen = trY.shape[0]
        
        # Generate state matrix
        X = np.zeros((trainLen, 1 + self.inputDim + self.Nr))
        x = np.zeros((self.Nr, 1))
        
        for i in range(trainLen):
            u = trX[i:i+1, :].T  # Keep as column vector
            x_dot = -x + np.tanh(self.Win @ u + self.Wr @ x + self.Wb)
            x = x + x_dot*self.dt
            
            X[i, :] = np.vstack([1, u, x]).ravel()
        
        self.traininternalState = X
        
        # Train readout weights
        X = X[washout:,:].T
        Y = trY[washout:].T
        self.Wout = Y @ X.T @ inv(X @ X.T + self.lambda_ * np.eye(X.shape[0])) # Using Ridge Regression
        
        y = self.Wout @ X
        return y.T
    
    def predict(self, prX, prY):
        """
        Computes the output given the data.
        
        Args:
            prX: Prediction input. A 2D array of size (sequenceLength, sequenceDimension)
                Use rough data before washout.
            prY: Prediction output target. Use rough data before washout.
            
        Returns:
            y: predicted output
        """
        
        predictLen = prY.shape[0]
        
        # Generate state matrix
        X = np.zeros((predictLen, 1 + self.inputDim + self.Nr))
        x = np.zeros((self.Nr, 1))
        
        for i in range(predictLen):
            u = prX[i:i+1, :].T  # Keep as column vector
            x_dot = -x + np.tanh(self.Win @ u + self.Wr @ x + self.Wb)
            x = x + x_dot*self.dt
            
            X[i, :] = np.vstack([1, u, x]).ravel()
        
        self.predictinternalState = X

        X = X.T
        y = self.Wout @ X
        return y.T

    def run_onestep(self, u):
        """
        Runs the network for one step given input u.
        
        Args:
            u: input at current timestep. A 2D array of size (1, sequenceDimension)
        """
        if self.internalState is None:
            x = self.initialState # Start from initial state
        else:
            x = self.internalState[-1, 1 + self.inputDim:].reshape(-1, 1)  # Get last reservoir state

        u = u.T  # Keep as column vector
        x_dot = -x + np.tanh(self.Win @ u + self.Wr @ x + self.Wb)
        x = x + x_dot*self.dt
        
        if self.internalState is None:
            self.internalState = np.hstack([1, u.ravel(), x.ravel()]).reshape(1, -1)
        else:
            self.internalState = np.vstack([self.internalState, np.hstack([1, u.ravel(), x.ravel()])])
        
        return 0
    
