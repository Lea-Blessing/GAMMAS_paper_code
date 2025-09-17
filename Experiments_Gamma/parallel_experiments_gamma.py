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


def generate_samples(my_dictionary, number, noise_variance,starting_point, proposal_variance,  burn_in = 300, number_samples = 10000, noise_data = 'Data/noise.npy',model = 'quadratic', N_c = 30, h_c = 6.5, bounds = ((0.1,10.0),(0.1,10.0)), true_coeffs = [1.0,2.0]):
    """
    Generates samples from the posterior distribution via Metropolis Hastings

    Parameters:
        noise_variance:    real number, variance of the considered noise
        starting_point:    array, initial samples of the chain
        proposal_variance: real number, variance of the proposal distribution
        burn_in:           integer, length of burn-in period
        number_samples:    integer, number of generated samples
        noise_data:        npy file containing the generated noise
        model:             string, either 'quadratic', 'trigonometric' or 'high_dimensional'
        N_c:               integer, number of points for discretization of circular boundary
        h_c:               real number, mesh resolution
        bounds:            touple of touples, admissible range of parameter vectors
        true_coeffs:       np array, true parameter vector of diffusion coefficient
    
    Returns:
        samples:        array, generated samples
        endtime:        real number, required computation time 
        acceptance_vec: array (binary), kept track of accepance/rejection history
    """
    noise_path = os.path.join(script_dir, noise_data)
    bounds = bounds
    inverse_solver_bayes_noisy = bayesian_inversion_log(true_coeffs, N_c = N_c, h_c = h_c, model = model, seed=seeds[number]) 
    noise = np.load(noise_path)
    inverse_solver_bayes_noisy.set_noisy_data(noise, noise_variance)
    inverse_solver_bayes_noisy.set_specifications(proposal_variance, bounds, burn_in = burn_in, noise = 'true')
    starttime = time.time()
    samples = inverse_solver_bayes_noisy.generate_samples(number_samples, starting_point)
    endtime = time.time() - starttime
    acceptance_vec = inverse_solver_bayes_noisy.acceptance_vector
    my_dictionary[number] = samples, endtime, acceptance_vec

    return


if __name__ == "__main__":

    # Start multiprocessing
    manager = mp.Manager()
    results_experiments = manager.dict()
    results_experiments_refined = manager.dict()
    processes = list()

    starting_point = [5.0,5.0]
    noise_A = 'Data/Bayesian_Inversion/noise_quadratic_A.npy'
    noise_B = 'Data/Bayesian_Inversion/noise_quadratic_B.npy'

    tasks_experiments = [
            {"target": generate_samples, "args": (results_experiments, 0, 0.1, starting_point, 0.005, 1000, 10000, noise_A, 'quadratic', 30, 6.5,   ((0.1,10.0),(0.1,10.0)), [1.0,2.0])},
            {"target": generate_samples, "args": (results_experiments, 1, 0.1, starting_point, 0.001, 1000, 10000, noise_A, 'quadratic', 30, 6.5,   ((0.1,10.0),(0.1,10.0)), [1.0,2.0])},
            {"target": generate_samples, "args": (results_experiments, 2, 0.1, starting_point, 0.005, 1000, 10000, noise_B, 'quadratic', 35, 15.33, ((0.1,10.0),(0.1,10.0)), [1.0,2.0])},
            {"target": generate_samples, "args": (results_experiments, 3, 0.1, starting_point, 0.001, 1000, 10000, noise_B, 'quadratic', 35, 15.33, ((0.1,10.0),(0.1,10.0)), [1.0,2.0])},
        ]

    # Run 3 chains in parallel ############################################################################################
    for i, task in enumerate(tasks_experiments):
        print(f"Starting process {i}")
        p = mp.Process(target=task["target"], args=task["args"])
        processes.append(p)
        p.start()
        pass 
        
    for process in processes:
        process.join()
        pass

    # Save the results dictionary to the Data folder
    experiment_results_path = os.path.join(script_dir, 'Data/Bayesian_Inversion/results_experiments.pkl')
    regular_dictionary_experiments = dict(results_experiments)
    with open(experiment_results_path, 'wb') as file:
        pickle.dump(regular_dictionary_experiments, file)

    print("All processes finished")
    