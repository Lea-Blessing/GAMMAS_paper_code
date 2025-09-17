import numpy as np
import multiprocessing as mp 
import time
from forward_problem_bayes import *
from bayesian_inversion import *
from data_visualization import *
import pickle
import os

# Get the absolute path to the folder containing the script
script_dir = os.path.dirname(os.path.abspath(__file__))

seeds = [100, 110, 120, 130, 140, 150, 160, 170, 180]

def log_posterior_data_generation(my_dictionary, number,noise_variance, noise_data = 'Data/noise.npy',model = 'quadratic', N_c = 30, h_c = 6.5, bounds = ((0.1,10.0),(0.1,10.0)), true_coeffs = [1.0,2.0], seed_number = 0):
    """
    Evaluates the log posterior

    Parameters:
        noise_variance: real number, variance of the considered noise
        noise_data:     npy file containing the generated noise
        model:          string, either 'quadratic', 'trigonometric' or 'high_dimensional'
        N_c:            integer, number of points for discretization of circular boundary
        h_c:            real number, mesh resolution
        bounds:         touple of touples, admissible range of parameter vectors
        true_coeffs:    np array, true parameter vector of diffusion coefficient

    Returns:
        log_posterior_grid : np.array of evaluations
    """
    noise_path = os.path.join(script_dir, noise_data)
    bounds = bounds
    inverse_solver_bayes_noisy = bayesian_inversion_log(true_coeffs, N_c = N_c, h_c = h_c, model = model, seed=seeds[seed_number])
    noise = np.load(noise_path)
    inverse_solver_bayes_noisy.set_noisy_data(noise, noise_variance)
    inverse_solver_bayes_noisy.set_specifications(0.001, bounds, burn_in = 300, noise = 'true')
    log_posterior_grid = generate_data_log_posterior(inverse_solver_bayes_noisy.log_posterior, ((0.1,5.0),(0.1,5.0)))
    my_dictionary[number] = log_posterior_grid
    
    return

def generate_samples(my_dictionary, number, noise_variance, starting_point, proposal_variance, number_samples = 10000, noise_data = 'Data/noise.npy', model = 'quadratic', N_c = 30, h_c = 6.5, bounds = ((0.1,10.0),(0.1,10.0)),true_coeffs = [1.0,2.0], seed_number = 0): 
    """
    generates three Markov chains with given parameters

    Parameters:
        noise_variance:    real number, variance of the considered noise
        starting_points:   arrays, initial samples of the chain
        proposal_variance: real number, variance of the proposal distribution
        number_samples:    integer, number of generated samples
        noise_data:        npy file containing the generated noise
        model:             string, either 'quadratic', 'trigonometric' or 'high_dimensional'
        N_c:               integer, number of points for discretization of circular boundary
        h_c:               real number, mesh resolution
        bounds:            touple of touples, admissible range of parameter vectors
        true_coeffs:       np array, true parameter vector of diffusion coefficient

    Returns:
        samples1 : array of samples of first chain
        samples2 : array of samples of second chain
        samples3 : array of samples of third chain
    """
    noise_path = os.path.join(script_dir, noise_data)
    bounds = bounds
    inverse_solver_bayes_noisy = bayesian_inversion_log(true_coeffs, N_c = N_c, h_c = h_c, model = model, seed=seeds[seed_number]) 
    noise = np.load(noise_path)
    inverse_solver_bayes_noisy.set_noisy_data(noise, noise_variance)
    inverse_solver_bayes_noisy.set_specifications(proposal_variance, bounds, burn_in = 0, noise = 'true')
    starttime = time.time()
    samples = inverse_solver_bayes_noisy.generate_samples(number_samples, starting_point)
    endtime = time.time() - starttime
    acceptance_vec = inverse_solver_bayes_noisy.acceptance_vector
    my_dictionary[number] = samples, endtime, acceptance_vec
    
    return


if __name__ == "__main__":

    # Start multiprocessing
    manager = mp.Manager()
    results_preparations = manager.dict()
    processes = list()
    noise_A = 'Data/Bayesian_Inversion/noise_quadratic_A.npy'
    noise_B = 'Data/Bayesian_Inversion/noise_quadratic_B.npy'
    starting_points = [[0.5,0.5],[7.5,7.5]]

    tasks_preparations = [
        {"target": log_posterior_data_generation, "args": (results_preparations, 0, 0.1, noise_A, 'quadratic', 30, 6.5, ((0.1,10.0),(0.1,10.0)), [1.0,2.0], 0)},
        {"target": generate_samples,              "args": (results_preparations, 1, 0.1, starting_points[0], 0.005, 10000,  noise_A, 'quadratic', 30, 6.5,   ((0.1,10.0),(0.1,10.0)), [1.0,2.0], 1)},
        {"target": generate_samples,              "args": (results_preparations, 2, 0.1, starting_points[1], 0.005, 10000,  noise_A, 'quadratic', 30, 6.5,   ((0.1,10.0),(0.1,10.0)), [1.0,2.0], 2)},
        {"target": generate_samples,              "args": (results_preparations, 3, 0.1, starting_points[0], 0.001, 10000,  noise_A, 'quadratic', 30, 6.5,   ((0.1,10.0),(0.1,10.0)), [1.0,2.0], 3)},
        {"target": generate_samples,              "args": (results_preparations, 4, 0.1, starting_points[1], 0.001, 10000,  noise_A, 'quadratic', 30, 6.5,   ((0.1,10.0),(0.1,10.0)), [1.0,2.0], 4)},
        {"target": generate_samples,              "args": (results_preparations, 5, 0.1, starting_points[0], 0.005, 10000,  noise_B, 'quadratic', 35, 15.33, ((0.1,10.0),(0.1,10.0)), [1.0,2.0], 5)},
        {"target": generate_samples,              "args": (results_preparations, 6, 0.1, starting_points[1], 0.005, 10000,  noise_B, 'quadratic', 35, 15.33, ((0.1,10.0),(0.1,10.0)), [1.0,2.0], 6)},
        {"target": generate_samples,              "args": (results_preparations, 7, 0.1, starting_points[0], 0.001, 10000,  noise_B, 'quadratic', 35, 15.33, ((0.1,10.0),(0.1,10.0)), [1.0,2.0], 7)},
        {"target": generate_samples,              "args": (results_preparations, 8, 0.1, starting_points[1], 0.001, 10000,  noise_B, 'quadratic', 35, 15.33, ((0.1,10.0),(0.1,10.0)), [1.0,2.0], 8)},
    ] 

    # Run 3 chains in parallel ########################################################################
    for i, task in enumerate(tasks_preparations):
        print(f"Starting process {i}")
        p = mp.Process(target=task["target"], args=task["args"])
        processes.append(p)
        p.start()
        pass 
        
    for process in processes:
        process.join()
        pass

    # Save the results dictionary to the Data folder
    results_path = os.path.join(script_dir, 'Data/Bayesian_Inversion/results_preparations.pkl')
    regular_dictionary_preparations = dict(results_preparations)
    with open(results_path, 'wb') as file:
        pickle.dump(regular_dictionary_preparations, file)

    print("All processes finished")
    
    