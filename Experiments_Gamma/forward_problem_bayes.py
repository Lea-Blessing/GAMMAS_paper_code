#!/usr/bin/env python
# coding: utf-8

# FE solver for the elliptic problem: nabla_x (gamma(x) nabla_x u(x)) = 0 on unit circle with Dirichlet boundary conditions.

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
    


################################### Class for fem solver ###################################
#
############################################################################################
class forward_problem_Bayes():
    """
    FE-solver for the elliptic problem on unit circle with Dirichlet boundary conditions.
    Easy diffusion coefficient gamma(x) = c_1 + c_2*x_1^2
    Computes DN map evaluations of forward map (ie. DN map) at the midpoints of the boundary facets.
    Midpoints are necessary because point evaluations at vertices are not well-defined since piecewise constant gradient has discontinuity at vertices.
    Increased efficiency: precompute the midpoint evaluations for the gradients of the FEM basis functions and the gamma basis functions (offline phase)
    and then only need matrix vector operations to assemble for current coefficients (online phase)
    Data are stored as follows: j-th row corresponds to solution regarding j-th boundary condition, and elements in row are evaluations at all boundary facet midpoints.
    """
    
    def __init__(self,true_coeffs_init, N_c = 35, h_c =15.33): 
        """
        Initializes the FE solver to make it reusable. 

        Parameters:
            true_coeffs_init   : np.array of the true coefficients
            N_c                : integer, number of segments for polygonal approximation of circle
            h_c                : positive, real number, resolution of the circle mesh
        
        Returns:
            None
        """
        # Generate circular mesh and associated FEM function space. V is piecewise linear solution space, V_DG is piecewise constant space for gradient of solution
        self.domain = Circle(Point(0.,0.),1.0,N_c)                                  
        self.mesh = generate_mesh(self.domain, h_c, "cgal") 
        self.V = FunctionSpace(self.mesh, 'Lagrange', 1)
        self.V_DG = FunctionSpace(self.mesh, 'DG', 0) 

        # Define boundary condition for circular domain
        boundary_marker = 'on_boundary' 
        self.bc = DirichletBC(self.V, Constant(0), boundary_marker)

        # Define the right hand side vector of the linear system that needs to be solved for the forward solution
        self.bc_vector_LU = np.zeros(self.V.dim())
        self.boundary_dofs = self.bc.get_boundary_values()
        self.boundary_dof_indices = list(self.boundary_dofs.keys())

        # Define the midpoints and 2D normal vectors on the boundary facets
        self.boundary_midpoints = []
        self.normal_vectors_facets = []
        self.get_facet_midpoints_and_normal_vectors()

        # Define precomputable boundary derivatives of FEM basis functions
        self.basis_functions = []
        self.get_basis_functions()
        self.boundary_derivative_eval_matrix = np.zeros((self.V.dim(),len(self.boundary_midpoints)))
        self.get_boundary_derivative_basis_evaluations()

        # Define trial and test functions
        self.u = TrialFunction(self.V)
        self.v = TestFunction(self.V)
       
        # Initialize diffusion coefficient
        self.gamma_evals = np.zeros(len(self.boundary_midpoints))
        
        # Initialize solution vector
        self.solution_vector = np.zeros(self.V.dim())

        # Precompute Boundary Condition vectors
        self.bc_vectors_LU = np.zeros((self.V.dim(),self.V.dim()))
        self.precompute_boundary_conditions()

        # Generate the precomputable system matrix components A_1,A_2 
        self.phi1 = Constant(1)
        self.phi2 = Expression('x[0] * x[0]', element = self.V.ufl_element())
        A1 = self.phi1 * dot(grad(self.u), grad(self.v))*dx
        A2 = self.phi2 * dot(grad(self.u), grad(self.v))*dx
        self.A1_matrix = assemble(A1)
        self.A2_matrix = assemble(A2)

        # Generate the precomputable evaluations at the boundary midpoints of the gamma basis functions
        self.gamma_basis_functions = []
        self.gamma_basis_functions.append(self.phi1)
        self.gamma_basis_functions.append(self.phi2)
        self.gamma_eval_matrix = np.zeros((len(self.gamma_basis_functions),len(self.boundary_midpoints)))
        self.get_gamma_basis_evaluations() 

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
        # Iterate over all facets and select only the fancets on the boundary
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
                boundary_derivative_eval = np.dot(gradient_eval, self.normal_vectors_facets[k])
                self.boundary_derivative_eval_matrix[i,k] = boundary_derivative_eval

        return
    
    def get_gamma_basis_evaluations(self):
        """
        Computes the evaluations of the gamma boundary functions at the midpoints of the exterior facets

        Parameters:
            None

        Returns:
            None
        """
        # Iterate over all boundary midpoints
        for k in range(len(self.boundary_midpoints)):
            # Iterate over all gamma basis functions
            for l in range(len(self.gamma_basis_functions)):
                self.gamma_eval_matrix[l,k] = self.gamma_basis_functions[l](self.boundary_midpoints[k])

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
        # Iterate over all boundary conditions
        for j in range(len(self.boundary_dof_indices)):
            # Construct the corresponding entries
            b_numpy = np.zeros(self.V.dim())
            boundary_dof_index = self.boundary_dof_indices[j]
            b_numpy[boundary_dof_index] = 1.0

            # Store the data in the right data format for later use
            self.bc_vectors_LU[j,:] = b_numpy  

        return
    
    #################################### Things with LU Decomposition ####################################

    def set_gamma(self,coeffs):
        """
        Sets the coefficients for the diffusion coeff gamma, defines and assebles the system matrix and computes its LU decomposition
        Increased efficiency: coefficient-independent components A_1, A_2 of system matrix already assembled in init 

        Parameters:
            coeffs: np.array of values to set in the expression

        Returns:
            none
        """
        #Set gamma dependent quantities, but don't need gamma function explictly, only set coeffs since all quantities are precomputed with gamma basis functions, function: self.gamma = Expression('c_1 + c_2 * x[0] * x[0]', element = self.V.ufl_element(), c_1 = coeffs[0], c_2 = coeffs[1])
        self.gamma_evals = coeffs @ self.gamma_eval_matrix 
        self.A_matrix_LU = coeffs[0]*self.A1_matrix + coeffs[1]*self.A2_matrix
        self.bc.apply(self.A_matrix_LU)

        # convert to sparse matrix
        self.A_matrix_LU_sparse = sparse.csc_matrix(self.A_matrix_LU.array()) 

		# compute LU-decomposition                               
        self.LU = linalg.splu(self.A_matrix_LU_sparse)                   
         
        return
    
    def set_boundary_condition_vector(self,j):
        """
        Sets the right hand side (numpy array) of the linear system according to given bc and precomputed bc vectors

        Parameters:
            j: integer, meaning we want to set the j-th boundary hat function as bc

        Returns:
            none
        """
        self.bc_vector_LU = self.bc_vectors_LU[j,:]

        return
    
    def forward_solve(self):  
        """
        Solves the variational problem (linear system with LU decomposition). The functions to set gamma and to set the Dirichlet BCs must have been called beforehand 
        
        Parameters:
            None
            But is only executable after set_gamma has been called as there, the system matrix is assembled
            
        Returns:
            none, since it sets self.solution_vector to the correct values.
        """
        self.solution_vector = self.LU.solve(self.bc_vector_LU) 
        
        return
    
    def get_DN_map_evaluations(self,bc): 
        """
        Sets the BCs, solves forward problem, computes a numpy array of the evaluations of the DN map at the midpoints of the boundary facets

        Parameters:
            bc : integer 'j' denoting the j-th hat function to be used as boundary condition

        Returns:
            np.array: DN_map evaluations at midpoints of boundary facets
        """
        self.set_boundary_condition_vector(bc)
        self.forward_solve()

        # Compute DN map evaluations
        DN_map_evaluations = np.zeros(len(self.boundary_midpoints))
        solution_derivative_evals = self.solution_vector @ self.boundary_derivative_eval_matrix
        DN_map_evaluations = self.gamma_evals * solution_derivative_evals

        return DN_map_evaluations
    
    def forward_map_Bayes(self,coeffs): 
        """
        Sets the diffusion coefficient, calculates the DN map evaluations for all BCs and all boundary facet mid points

        Parameters:
            coeffs: list or np.array of the coefficients of the diffusion coefficient gamma
        
        Returns:
            data: np.array of dimension len(self.boundary_dof_indices) x len(self.boundary_dof_indices), the rows correspond to one bc
        """
        self.set_gamma(coeffs)
        data = np.zeros((len(self.boundary_dof_indices),len(self.boundary_midpoints)))

        for j in range(len(self.boundary_dof_indices)):
            data[j,:] = self.get_DN_map_evaluations(j)

        return data
