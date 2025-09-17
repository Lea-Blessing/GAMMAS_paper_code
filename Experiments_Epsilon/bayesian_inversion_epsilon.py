#!/usr/bin/env python
# coding: utf-8

# FE solver for the PME using FEM in space and FD in time

# import required modules
from dolfin import *
import numpy as np
from numpy.linalg import norm
from mshr import *
from copy import copy
import scipy.sparse.linalg as linalg
import scipy.sparse as sparse
import scipy.linalg
from scipy.optimize import minimize
import scipy.stats as stats
import time
from petsc4py import PETSc
from scipy.integrate import simps


# preparations
set_log_level(50)
parameters['reorder_dofs_serial'] = False # prevents fenics from re-ordering elements in vectors - required for point evalutations
    


################################### Class for fem solver ###################################
#
############################################################################################
class forward_problem_Bayes_epsilon():
    """
    FE-solver for the PME with quadratic diffusion coefficient and quadratic epsilon coefficient
    """

    def __init__(self, true_coeffs, gamma_coeffs = [1.0,0.0], T = 1.0, N_t=10, N_c = 30, h_c =6.5):
        """
        Initializes the FE solver to make it reusable. 

        Parameters:
            true_coeffs_init   : np.array of the true coefficients
            gamma_coeffs       : np.array of the diffusion coefficient parameter vector
            N_c                : integer, number of segments for polygonal approximation of circle
            h_c                : positive, real number, resolution of the circle mesh
            T                  : final time
            N_t                : number of timesteps

        Returns:
            None
        """
        # Specifications PME
        self.m = 3.0
        self.true_coeffs = true_coeffs

        # Specifications timestepping
        self.T = T                       
        self.num_steps = N_t   
        self.dt = self.T / self.num_steps    
        self.t=0            

        # Generate circular mesh and associated FEM function space. V is piecewise linear solution space, V_DG is piecewise constant space for gradient of solution
        self.domain = Circle(Point(0.,0.),1.0,N_c)                                  
        self.mesh = generate_mesh(self.domain, h_c, "cgal") 
        self.V = FunctionSpace(self.mesh, 'Lagrange', 1)
        self.V_DG = FunctionSpace(self.mesh, 'DG', 0)

        # Specifications Gamma
        self.gamma = Expression('c1 + c2*x[0]*x[0]', element = self.V.ufl_element(), c1 = gamma_coeffs[0], c2 = gamma_coeffs[1])

        # Define boundary of mesh
        self.boundary_marker = 'on_boundary' 
        self.boundary_functions = []
        self.generate_boundary_conditions()
        self.time_functions = []
        self.generate_time_functions()

        # Define the midpoints and 2D normal vectors on the boundary facets
        self.boundary_midpoints = []
        # self.additional_points = []
        self.normal_vectors_facets = []
        self.get_facet_midpoints_and_normal_vectors()

        # Define precomputable boundary derivatives of FEM basis functions
        self.basis_functions = []
        self.get_basis_functions()
        self.basis_eval_matrix = np.zeros((self.V.dim(),len(self.boundary_midpoints)))
        self.get_basis_evaluations()
        self.boundary_derivative_eval_matrix = np.zeros((self.V.dim(),len(self.boundary_midpoints)))
        self.get_boundary_derivative_basis_evaluations()

        # Define initial condition 
        self.u_0 = Constant(0)
        self.u_n = interpolate(self.u_0, self.V)

        # Define trial and test functions
        self.u = Function(self.V)
        self.v = TestFunction(self.V) 

        # Initialize solution vector
        self.solution_vector = np.zeros(self.V.dim())
        self.U = np.zeros((self.V.dim(), self.num_steps))


        return
    
    #############################################################################################
    #   Offline Phase
    #############################################################################################
    def generate_boundary_conditions(self):
        """
        Extracts the hat functions of the FE basis of the vertices on the boundary

        Parameters:
            None

        Returns:
            None
        """
        # Extract boundary vertices
        boundary_condition = DirichletBC(self.V, Constant(0), self.boundary_marker)
        boundary_dofs = boundary_condition.get_boundary_values().keys()

        for dof in boundary_dofs:
            phi = Function(self.V)
            vertex_values = np.zeros(self.V.dim())
            vertex_values[dof] = 1.0
            phi.vector().set_local(vertex_values)
            self.boundary_functions.append(phi**(1/self.m))

        return
    
    def generate_time_functions(self):
        """
        Precomputes the evaluations of chi(t) at the discrete time steps t_n

        Parameters:
            None
        
        Returns:
            None
        """
        t=0
        for n in range(self.num_steps):
            t += self.dt
            if t <= 0.5:
                self.time_functions.append(Constant(0))
            elif t < 1.0:
                c = 0.5*np.sin(2*np.pi*(t-0.75)) + 0.5
                self.time_functions.append(Constant(c)) 
            else:
                self.time_functions.append(Constant(1))
        return
    
    def get_facet_midpoints_and_normal_vectors(self):
        """"
        Determines the facet midpoints and normal vectors of each boundary facet
        and stores them in global lists

        Parameters:
            None

        Returns:
            None
        """
        # Iterate over all facets and select only the facets on the boundary
        for facet in facets(self.mesh):
            if facet.exterior(): 
                midpoint = facet.midpoint()
                normal_vector = facet.normal().array()[:2]

                self.boundary_midpoints.append(midpoint)
                self.normal_vectors_facets.append(normal_vector)

        return
    
    def get_basis_functions(self):
        """"
        Assembles all FEM basis functions and stores them in global list

        Parameters: 
            None

        Returns:
            None
        """
        # Iterate over all vertices
        for i in range(self.V.dim()):
            vertex_values = np.zeros(self.V.dim())
            phi = Function(self.V)
            # Set coefficient vector to be i-th unit vector
            vertex_values[i] = 1.0
            phi.vector().set_local(vertex_values)
            self.basis_functions.append(phi)

        return 
    
    def get_basis_evaluations(self):
        """"

        Parameters: 
            None

        Returns:
            None
        """
        # Iterate over all vertices
        for i in range(self.V.dim()):
            for m in range(len(self.boundary_midpoints)):
                self.basis_eval_matrix[i,m] = self.basis_functions[i](self.boundary_midpoints[m])

        return 
    
    def get_boundary_derivative_basis_evaluations(self):
        """"
        Compute the evaluations of the boundary derivatives of the FEM functions at the midpoints of the exterior facets

        Parameters:
            None

        Returns:
            None
        """
        # Iterate over all boundary midpoints
        for k in range(len(self.boundary_midpoints)):
            # Iterate over all basis functions
            for i in range(self.V.dim()):
                basis_function = self.basis_functions[i]
                # Projections onto DG space to enable point evaluations
                projected_gradient_basis_function_1 = project(basis_function.dx(0),self.V_DG)
                projected_gradient_basis_function_2 = project(basis_function.dx(1),self.V_DG)
                # Evaluate gradient, compute dot product with corresponding normal vector
                gradient_eval = [projected_gradient_basis_function_1(self.boundary_midpoints[k]), projected_gradient_basis_function_2(self.boundary_midpoints[k])]
                boundary_derivative_eval = self.gamma(self.boundary_midpoints[k])*np.dot(gradient_eval, self.normal_vectors_facets[k])
                self.boundary_derivative_eval_matrix[i,k] = boundary_derivative_eval

        return
    

    #############################################################################################
    #   Online Phase
    #############################################################################################
    def set_epsilon(self,coeffs):
        """
        Defines the true epsilon coefficient based on the true parameter vector

        Parameters:
            coeffs: np.array [c1,c2] of the true parameter values
        
        Returns:
            None
        """
        self.epsilon = Expression('c1 + c2*x[0]*x[0]', element = self.V.ufl_element(), c1 = coeffs[0], c2 = coeffs[1])
        return
    
    def forward_solve(self, bc):
        """
        Time-stepping for solving the non-linear, time-dependent PDE

        Parameters:
            bc: number j of current boundary condition (ie. hat function for j-th boundary vertex)

        Returns:
            none
        """
        t=0
        for n in range(self.num_steps):
            t += self.dt
    
            self.M = (self.epsilon*(self.u - self.u_n)/self.dt * self.v) *dx                                                             
            self.A = (self.gamma*dot(grad(self.u**self.m), grad(self.v))) *dx   
            boundary_condition = self.time_functions[n] * self.boundary_functions[bc] 
            self.bc = DirichletBC(self.V, boundary_condition, self.boundary_marker)

            solve(self.M + self.A == 0, self.u, self.bc, solver_parameters={"newton_solver":{"relative_tolerance": 1e-8}})    
            u_coeff_vector = self.u.vector().get_local()      
            self.U[:,n] = copy(u_coeff_vector)                
            self.u_n.assign(copy(self.u))
        
        return
    
    def get_DN_map_evaluations(self,bc):
        """
        Returns a numpy array of the evaluations of the DN map at discrete time steps and boundary facet midpoints.

        Parameters:
            bc: number of boundary function j, j=1,...,N_B

        Returns:
            DN_map_eval.flatten(): flattened DN map evaluation matrix
        """
        self.forward_solve(bc)
        DN_map_eval = ((self.m-1)*(self.U.T @ self.basis_eval_matrix)**2)*(self.U.T @ self.boundary_derivative_eval_matrix)

        return DN_map_eval.flatten()
    
    def forward_map_Bayes(self,coeffs):
        """
        Computes the forward map of DN map evaluations of all boundary conditions

        Parameters:
            coeffs: numpy array of epsilon parameter vector in which the forward response shall be evaluated

        Returns:
            data: numpy array of the DN map evaluations for all boundary functions in all time steps and boundary facet midpoints.
        """
        self.set_epsilon(coeffs)
        data = np.zeros((len(self.boundary_functions),self.num_steps*len(self.boundary_midpoints)))

        for j in range(len(self.boundary_functions)):
            data[j,:] = self.get_DN_map_evaluations(j)

        return data
    


#########################################################################################
# Class for Bayesion Inversion with Logarithmic Quantities
############################################################################################
class bayesian_inversion_log():
    """
    Bayesian Inversion using Metropolis Hastings algorithm to generate samples. 
    Here, we sample from the log-posterior since the posterior seems to almost resemble an indicator function for the true coefficients, which makes sampling quite difficult
    """
    
    def __init__(self, true_coeffs, gamma_coeffs = [1.0,0.0], T = 1.0, N_t=10, N_c = 30, h_c = 6.5, seed = None ):
        """
        Initializes everything for the inversion

        Parameters:
            true_coeffs: numpy array of true epsilon parameter vector
            gamma_coeffs: numpy array of gamma parameter vector. Default is gamma = 1.
            T: end time of the PME
            N_T: number of timesteps
            N_c: number of segments for polygonal approximation of unit circle
            h_c: mesh refinement
            solver: 'normal' for standard nonlinear FEM approach, 'fast' for linearization idea (should not be used in our experiments)
        """
        self.generator = np.random.default_rng(seed = seed)
        self.true_coeffs = true_coeffs
        self.forward_solver = forward_problem_Bayes_epsilon(true_coeffs, gamma_coeffs, T, N_t, N_c, h_c)
        self.forward_solver_true_data = forward_problem_Bayes_epsilon(true_coeffs, [1.0,2.0], T, N_t, N_c, h_c)
        self.true_data = self.forward_solver_true_data.forward_map_Bayes(self.true_coeffs)

        return
    
    def generate_noise(self,variance_likelihood):
        """
        Generates the noisy data for the bayesian inversion

        Parameters:
            variance_likelihood: variance of the additive Gaussian noise

        Returns:
            none
        """
        # Generate multivariate normal random variable with mean true_data vector and given covariance
        true_data_flat = self.true_data.flatten()
        noise_flat = self.generator.normal(0, np.sqrt(variance_likelihood), true_data_flat.size)
        noise = noise_flat.reshape(self.true_data.shape)

        return noise
    
    def set_noisy_data(self, true_data, noise, variance_likelihood):
        """
        Prescribes the noisy data, this is necessary to complete the model.

        Parameters:
            noisy_data: numpy array of noisy data, generated via 'generate_noisy_data' function

        Returns:
            none
        """
        self.variance_likelihood = variance_likelihood
        self.noisy_data = true_data + noise

        return
    
    def set_noisy_model(self, noisy_data, variance_likelihood):
        """
        Set given noisy data

        Parameters:
            noisy_data:          np array of noisy data
            variance_likelihood: variance of the noise
        
        Returns:
            None
        """
        self.variance_likelihood = variance_likelihood
        self.noisy_data = noisy_data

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
            return 0.0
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
            if n % 100 == 0:
                print(n)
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
        return -self.log_likelihood(coeffs)
    
    def maximize_log_posterior(self, initial_guess, method):
        """
        Maximizzation of log posterior, ie minimizes the negative log posterior

        Parameters:
            initial guess: np.array, initial guess of coefficients
            method: 'L-BFGS-B' or 'Nelder-Mead'

        Returns:
            result: scipy.optimize object, result.x yields minimizer, result.fun yields value of minimum
        """
        result = minimize(self.objective_function, initial_guess,method= method, bounds= self.bounds, tol = 1e-6)
            
        return result
    