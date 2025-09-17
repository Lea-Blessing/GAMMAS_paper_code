#!/usr/bin/env python
# coding: utf-8

# FE solver for the elliptic problem: nabla_x (gamma(x) nabla_x u(x)) = 0 on (-1, 1)^2 with Dirichlet boundary conditions.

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

# preparations
set_log_level(50)
parameters['reorder_dofs_serial'] = False # prevents fenics from re-ordering elements in vectors - required for point evalutations
    

        
################################################################################################################
# Class for fem solver and classical inversion, easy diffusion coefficient 
################################################################################################################
class forward_problem_quadratic():
    """
    FE-solver for the elliptic problem on unit circle with Dirichlet boundary conditions.
    Computes DN maps and evaluation of forward map.
    Increased efficiency: LU decomposition of system matrix to speed up solving linear system, precomputation of coefficient independent components of system matrix
    """
    
    def __init__(self,true_coeffs_init, N_c = 35, h_c =15.33, bounds = ((0.1,10.0),(0.1,10.0))):
        """
        Initializes the FE solver to make it reusable. 

        Parameters:
            N_c                : integer, number of segments for polygonal approximation of circle
            h_c                : positive, real number, resolution of the circle mesh
            true_coeffs_init   : np.array of true coeffs
        
        Returns:
            None
        """
        self.bounds = bounds

        # Generate circular mesh and associated FEM function space
        self.domain = Circle(Point(0.,0.),1.0,N_c)                                  
        self.mesh = generate_mesh(self.domain, h_c, "cgal") 
        self.V = FunctionSpace(self.mesh, 'Lagrange', 1)
        self.V_boundary = FunctionSpace(self.mesh, 'Lagrange', 1, restriction='facet')

        # Define boundary condition for circular domain
        boundary_marker = 'on_boundary' 
        self.bc = DirichletBC(self.V, Constant(0), boundary_marker)

        # Define the right hand side vector of the linear system that needs to be solved for the forward solution
        self.bc_vector_LU = np.zeros(self.V.dim())
        self.boundary_dofs = self.bc.get_boundary_values()
        self.boundary_dof_indices = list(self.boundary_dofs.keys())
        self.n = FacetNormal(self.mesh)

        # Define trial and test functions
        self.u = TrialFunction(self.V)
        self.v = TestFunction(self.V)
       
        # Initialize diffusion coefficient
        self.gamma = Constant(0)
        
        # Define solution
        self.solution = Function(self.V) 

        # Precompute Boundary Condition vectors
        self.bc_vectors_LU = np.zeros((self.V.dim(),self.V.dim()))
        self.precompute_boundary_conditions()

        # Generate the precomputable system matrix components A_1,A_2 ###
        phi1 = Constant(1)
        phi2 = Expression('x[0] * x[0]', element = self.V.ufl_element())
        A1 = (phi1 * dot(grad(self.u), grad(self.v)))*dx
        A2 = (phi2 * dot(grad(self.u), grad(self.v)))*dx
        self.A1_matrix = assemble(A1)
        self.A2_matrix = assemble(A2)

        # Generate true data
        self.true_coefficients = true_coeffs_init
        self.true_data = []
        self.generate_true_data(self.true_coefficients)

        # Initialize noisy data
        self.noisy_data = []
        self.noise = 'false'

        return
    
    def generate_true_data(self,true_coeff):
        """
        Sets previously initialized the true data, to be exact it computes a DN map 'on the entire domain', 
        which we only use in a boundary integral in the following, so it does not matter if interior makes sense

        Parameters:
            true_coeff : np.array which contains the true coefficients
        
        Returns:
            none
        """
        # Define true gamma and assemble system matrix
        gamma_true = Expression('c_1 + c_2 * x[0] * x[0]', element = self.V.ufl_element(), c_1 = true_coeff[0], c_2 = true_coeff[1])
        A_matrix_true = true_coeff[0]*self.A1_matrix + true_coeff[1]*self.A2_matrix
        self.bc.apply(A_matrix_true)
        A_matrix_true = sparse.csc_matrix(A_matrix_true.array()) 

		# Compute LU-decomposition                               
        LU_true = linalg.splu(A_matrix_true)

        for j in range(len(self.boundary_dof_indices)):
            # Compute solution based on true gamma
            true_solution = Function(self.V)  
            b_true = self.bc_vectors_LU[j]
            u_true_vector = LU_true.solve(b_true) 
            true_solution.vector().set_local(u_true_vector)
            n = FacetNormal(self.mesh)
            Lambda_true = gamma_true * dot(grad(true_solution),n)

            # Store this data for later use
            self.true_data.append(Lambda_true)

        return
    
    def set_noise(self,noise):
        """
        Sets whether we consider noisy or noise-free data

        Parameters:
            noise: string, 'yes' if we want noisy data, 'no' for noise-free
        
        Returns:
            None
        """
        self.noise = noise
        return
    
    def generate_noise(self,noise_variance):
        """
        Generates the Gaussian measurement noise

        Parameters:
            noise_variance: variance of the iid Gaussian noise

        Returns:
            noise matrix: np array containing the generated noise
        """
        noise = Function(self.V_boundary)
        noise_matrix = np.random.normal(loc=0, scale=np.sqrt(noise_variance), size=(len(self.boundary_dof_indices), len(noise.vector()))) 
        
        return noise_matrix
    
    def set_noisy_data(self, noise_matrix):
        """
        Sets the noisy data

        Parameters:
            noise_matrix: np array containing the previously generated noise

        Returns:
            None
        """
        self.noise = 'true'
        for j in range(len(self.boundary_dof_indices)):
            noise = Function(self.V_boundary) 
            noise_vector = noise_matrix[j,:] 
            noise.vector().set_local(noise_vector)
            Lambda_noisy = self.true_data[j] + noise
            self.noisy_data.append(Lambda_noisy)

        return
    
    def precompute_boundary_conditions(self):
        """
        Precomputes the right hand side vectors of the linear system for all boundary conditions and and stores these numpy vectors in a numpy matrix.
        Need numpy vectors as right hand side when solving the linear system using LU decomposition

        Parameters:
            none
        
        Returns:
            none
        """
        for j in range(len(self.boundary_dof_indices)):
            # Construct the corresponding entries
            b_numpy = np.zeros(self.V.dim())
            boundary_dof_index = self.boundary_dof_indices[j]
            b_numpy[boundary_dof_index] = 1.0

            # Store the data in the right data format for later use
            self.bc_vectors_LU[j,:] = b_numpy  

        return
    
#################################### Things with LU Decomposition ####################################

    def set_gamma_LU(self,coeffs):
        """
        Sets the coefficients for the diffusion coeff gamma, defines and assebles the system matrix and computes its LU decomposition

        Parameters:
            coeffs: np.array of values to set in the expression

        Returns:
            none
        """
        self.gamma = Expression('c_1 + c_2 * x[0] * x[0]', element = self.V.ufl_element(), c_1 = coeffs[0], c_2 = coeffs[1])
        # Define and assemble system matrix
        self.A = (self.gamma*dot(grad(self.u), grad(self.v)))*dx
        self.A_matrix = assemble(self.A)
        self.bc.apply(self.A_matrix)
        # convert to sparse matrix
        self.A_matrix_sparse = sparse.csc_matrix(self.A_matrix.array()) 
		# compute LU-decomposition                               
        self.LU = linalg.splu(self.A_matrix_sparse)                     
         
        return
    
    def set_gamma_LU_precomputed(self,coeffs):
        """
        Sets the coefficients for the diffusion coeff gamma, defines and assebles the system matrix and computes its LU decomposition
        Increased efficiency: coefficient-independent components A_1, A_2 of system matrix already assembled in init 

        Parameters:
            coeffs: np.array of values to set in the expression

        Returns:
            none
        """
        self.gamma = Expression('c_1 + c_2 * x[0] * x[0]', element = self.V.ufl_element(), c_1 = coeffs[0], c_2 = coeffs[1])
        self.A_matrix_LU = coeffs[0]*self.A1_matrix + coeffs[1]*self.A2_matrix
        self.bc.apply(self.A_matrix_LU)
        # convert to sparse matrix
        self.A_matrix_LU_sparse = sparse.csc_matrix(self.A_matrix_LU.array()) 
		# compute LU-decomposition                               
        self.LU = linalg.splu(self.A_matrix_LU_sparse)                 
         
        return
    
    def set_boundary_condition_vector_LU(self,j):
        """
        Sets the right hand side (numpy array) of the linear system according to given bc and precomputed bc vectors

        Parameters:
            j: integer, meaning we want to set the j-th boundary hat function as bc

        Returns:
            none
        """
        self.bc_vector_LU = self.bc_vectors_LU[j,:]

        return
    
    def forward_solve_LU(self):  
        """
        Solves the variational problem (linear system with LU decomposition). The functions to set gamma and to set the Dirichlet BCs must have been called beforehand 
        
        Parameters:
            None
            But is only executable after set_gamma has been called as there, the system matrix is assembled
            
        Returns:
            none, since it sets self.solution (dolfin.function.function.Function) to the correct function.
        """
        # Get solution coefficient vector
        u_vector = self.LU.solve(self.bc_vector_LU) 

        # Define FEM solution function from this coefficient vector
        self.solution.vector().set_local(u_vector)
        
        return
    
    def get_DN_maps_norm_LU(self,bc):
        """
        Sets the BCs, solves forward problem, fetches the correct true data corresponding to the given bc 
        and computes the L^2(\partial D) norm of "current DN-map - true data"

        Parameters:
            bc : integer 'j' denoting the j-th hat function to be used as boundary condition

        Returns:
            norm_squared: positive real number that gives the L^2 error on the boundary of the difference "current DN-map - true data"
        """
        self.set_boundary_condition_vector_LU(bc)
        self.forward_solve_LU()
        Lambda = self.gamma * dot(grad(self.solution),self.n)
        if self.noise == 'false':
            Lambda_true = self.true_data[bc] 
            norm_squared = assemble((( Lambda - Lambda_true)*( Lambda - Lambda_true))*ds)
        else:
            Lambda_noisy = self.noisy_data[bc]
            norm_squared = assemble((( Lambda - Lambda_noisy)*( Lambda - Lambda_noisy))*ds)
        
        return norm_squared
    
    def forward_map_LU(self,coeffs):
        """
        Sets the diffusion coefficient, calculates the DN maps for all BCs and the actual forward map

        Parameters:
            coeffs: list or np.array of the coefficients of the diffusion coefficient gamma
        
        Returns:
            sum: real,positive number: value of forward map evaluation
        """
        self.set_gamma_LU_precomputed(coeffs)

        sum = 0
        for j in range(len(self.boundary_dof_indices)):
            norm_squared = self.get_DN_maps_norm_LU(j)
            sum = sum + sqrt(norm_squared) 

        return sum
    
    
############################################ Minimization Approaches ##################################################
    def minimize_forward_map(self, initial_guess, noise, minimization_method = 'l-BFGS-B', error_tol = 1e-6):
        """
        Minimize the forward map via scipy optimize. Options: method = 'L-BFGS-B' and bounds applicable or method= 'Nelder-Mead' without bounds

        Parameters:
            initial_guess: numpy array with initial guess of coefficients

        Returns:
            result: scipy.optimize object, result.x yields minimizer, result.fun yields value of minimum
        """
        self.noise = noise
        iteration_points = [np.copy(initial_guess)]
        
        def callback(iteration_point):
            iteration_points.append(np.copy(iteration_point))
            return
        
        result = minimize(self.forward_map_LU, initial_guess, tol=error_tol, method = minimization_method, bounds=self.bounds, callback=callback)
        
        return result, np.array(iteration_points)
