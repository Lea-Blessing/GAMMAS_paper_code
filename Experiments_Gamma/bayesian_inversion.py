#!/usr/bin/env python
# coding: utf-8

# Inverse Problem with Bayesian Inverssion. Sample via Metropolis Hastings Algorithm

# import required modules
import numpy as np
from numpy.linalg import norm
from forward_problem_bayes import *
import scipy.stats as stats
from scipy.optimize import minimize

        
#########################################################################################
# Class for Bayesion Inversion with Logarithmic Quantities
############################################################################################
class bayesian_inversion_log():
    """
    Bayesian Inversion using Metropolis Hastings algorithm to generate samples. 
    Here, we sample from the log-posterior since the posterior seems to almost resemble an indicator function for the true coefficients, which makes sampling quite difficult
    """
    
    def __init__(self, true_coeffs, N_c = 35, h_c = 15.33, model = 'quadratic', seed = None): 
        """
        Initializes everything for the inversion

        Parameters:
            true_coeffs: np array of true coefficients
            N_c:         number of segments for polynomial approximation of the unit circle
            h_c:         refinement parameter for mesh
            model:       'quadratic', 'trigonometric' or 'high-dimensional'

        Returns:
            None

        """
        self.generator = np.random.default_rng(seed = seed)
        if model == 'quadratic':
            self.forward_solver = forward_problem_Bayes(true_coeffs,N_c,h_c)
        else:
            print('Attention: wrong diffusion coefficient model')
        self.true_coeffs = true_coeffs
        self.true_data = self.forward_solver.forward_map_Bayes(self.true_coeffs)

        return

    def generate_noise(self,variance_likelihood):
        """
        Generates the noisy data for the bayesian inversion

        Parameters:
            variance_likelihood: variance of the additive Gaussian noise

        Returns:
            none
        """
        true_data_flat = self.true_data.flatten()
        noise_flat = self.generator.normal(0, np.sqrt(variance_likelihood), true_data_flat.size)
        noise = noise_flat.reshape(self.true_data.shape)

        return noise
    
    def set_noisy_data(self, noise, variance_likelihood):
        """
        Prescribes the noisy data, this is necessary to complete the model.

        Parameters:
            noisy_data: numpy array of noisy data, generated via 'generate_noisy_data' function

        Returns:
            none
        """
        self.variance_likelihood = variance_likelihood
        self.noisy_data = self.true_data + noise

        return
    
    def set_specifications(self, covariance_proposal, bounds, burn_in = 1000, noise = 'true'):
        """
        Completes the setup of the numerical experiment

        Parameters:
            covariance_proposal: variance for the proposal generation, ie. \sigma_p^2 = 0.01
            bounds: domain on ehich prior is non-zero
            burn_in: length of burn-in period
            noise: if true, we work with noisy data, if false we work with noise-free data
        
        Returns:
            None
        """
        self.covariance_proposal = covariance_proposal
        self.burn_in = burn_in
        self.bounds = bounds
        if noise == 'false':
            self.data = self.true_data
        else:
            self.data = self.noisy_data

        return

    def log_prior(self,coeffs):
        """
        Prior is defined as bivariate uniform distribution over the rectangle [lower_bound_c1, upper_bound_c2] x [lower_bound_c2, upper_bound_c2]

        Parameters: 
            coeffs: np.array containing the coefficients for gamma

        Returns:
            real number: evaluation of bivariate uniform density at point coeffs
        """
        if np.all(np.array([self.bounds[i][0] <= coeffs[i] and coeffs[i] <= self.bounds[i][1] for i in range(len(self.true_coeffs))])):
            normalizing_vector = np.array([self.bounds[i][1] - self.bounds[i][0] for i in range(len(self.true_coeffs))])
            normalizing_constant = np.prod(normalizing_vector) 
            return np.log(1.0/normalizing_constant)
        else:
            return -np.infty
    
    def log_likelihood(self, coeffs):
        """
        Log Likelihood is defined as the logarithm of the Gaussian distribution where the argument is the evaluation of the forward map, ie. the difference of true and current DN maps

        Parameters:
            coeffs: np.array containing the coefficients for gamma

        Returns:
            log_likelihood_eval: real number, evaluation of the likelihood at point coeffs
        """
        forward_map = self.forward_solver.forward_map_Bayes(coeffs)
        log_likelihood_eval = - 1/(2*self.variance_likelihood)* np.linalg.norm(forward_map-self.data, 'fro')**2

        return log_likelihood_eval
    
    def log_posterior(self,coeffs):
        """
        Log Posterior is defined as Log(Likelihood*Prior) = Log(likelihood) + Log(prior)

        Parameters:
            coeffs: np.array containing the coefficients for gamma

        Returns:
            real number: evaluation of log posterior at point coeffs
        """
        # If the coeffs would be zero (ie. if this is proposed at some point) then likelihood cannot be evaluated as forward run doesn't work
        if self.log_prior(coeffs) == -np.infty:
            return -np.infty
        
        return self.log_likelihood(coeffs) + self.log_prior(coeffs)
    
    def proposal(self, coeffs):
        """
        Generate a proposal from the Normal distribution with mean coeffs (np.array) and given covariance

        Parameters:
            coeffs: np.array containing the coefficients for gamma

        Returns:
            proposal: np.array with new proposed coefficients
        """
        proposal = coeffs + self.generator.normal(0, np.sqrt(self.covariance_proposal), len(self.true_coeffs))

        return proposal
    
    def generate_samples(self, number_samples, starting_point):
        """
        Draws samples from log posterior via Metropolis Hastings

        Parameters:
            number_samples: int, number of samples that need to be generated

        Returns:
            samples: np.array of size number_samples which contains the generated samples
        """
        samples_with_burnin = np.zeros((number_samples+self.burn_in,len(self.true_coeffs)))

        initial_coeffs = starting_point

        # Generate new samples
        coeffs_old = initial_coeffs
        self.acceptance_vector = np.zeros(number_samples + self.burn_in)
        log_posterior_old = self.log_posterior(coeffs_old)

        for n in range(number_samples+self.burn_in):
            if n == self.burn_in:
                print('burn-in finished')
            # Generate proposal
            y = self.proposal(coeffs_old)
            log_posterior_proposal = self.log_posterior(y)
            u = self.generator.random(size=1)
            # Acceptance probability
            alpha_log = log_posterior_proposal - log_posterior_old
            # Accept or reject
            if np.log(u) < alpha_log:
                coeffs_new = y
                self.acceptance_vector[n] = 1.0
                log_posterior_old = log_posterior_proposal
            else:
                coeffs_new = coeffs_old

            samples_with_burnin[n,:] = coeffs_new
            coeffs_old = coeffs_new   

        return samples_with_burnin
    

    ######################## Preparations for possible MAP Estimate or something like that ##################################################
    def objective_function(self,coeffs):
        """
        Sets the negative log_posterior as objective function that needs to be minimized (since the log_posterior should have maximum at true coefficients)

        Parameters:
            coeffs: np.array of coefficients for gamma

        Returns:
            function evaluation of negative log posterior at point coeffs
        """
        return -self.log_posterior(coeffs)
    
    def maximize_log_posterior(self, initial_guess):
        """
        Maximizzation of log posterior, ie minimizes the negative log posterior

        Parameters:
            initial guess: np.array, initial guess of coefficients

        Returns:
            result: scipy.optimize object, result.x yields minimizer, result.fun yields value of minimum
        """
        result = minimize(self.objective_function, initial_guess, method= 'L-BFGS-B', bounds= self.bounds, tol = 1e-8)

        return result
    
    



