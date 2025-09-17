import numpy as np
import multiprocessing as mp 
import time
from bayesian_inversion_epsilon import *
from data_visualization_epsilon import *
import pickle
import os

# Set the seeds
seeds = [100, 110, 120, 130, 140, 150, 160, 170, 180]

# Get the absolute path to the folder containing the script
script_dir = os.path.dirname(os.path.abspath(__file__))

def log_posterior_data_generation(my_dictionary, number, noise_variance, noise_data = 'Data/noise_meshA.npy', gamma = 'constant', N_c = 30, h_c = 6.5):
    """
    Generate the data for plotting the log-posterior

    Parameters:
        my_dictionary: dictionary of the multiprocessor
        number: number of the processor
        noise_variance: variance of the generated measurement noise
        noise_data: path to generated noisy measurement data
        gamma: string, either 'constant' or 'quadratic'
        N_c: number of segments for polygonal approximation of unit circle
        h_c: mesh refinedment

    Returns:
        None
    """
    noise_path = os.path.join(script_dir, noise_data)
    bounds = ((1.0,4.0),(3.5,6.5))
    noise = np.load(noise_path)
    if gamma == 'quadratic':
        inverse_solver_bayes_noisy = bayesian_inversion_log([2.0,5.0],gamma_coeffs= [1.04446742, 1.98523748], T=1.5, N_t = 20, N_c = N_c, h_c = h_c, seed = seeds[number])
        true_data_path = os.path.join(script_dir, 'Data/new_true_data_meshA.npy')
        true_data = np.load(true_data_path)
        inverse_solver_bayes_noisy.set_noisy_data(true_data, noise, noise_variance)
    inverse_solver_bayes_noisy.set_specifications(0.001, bounds, burn_in = 300, noise = 'true')
    log_posterior_grid = generate_data_log_posterior(inverse_solver_bayes_noisy.log_posterior, bounds)
    my_dictionary[number] = log_posterior_grid   

    return

def generate_samples(my_dictionary, number, noise_variance, starting_point, proposal_variance, burn_in = 300, number_samples = 1000, noise_data = 'Data/noise_meshA.npy', gamma = 'constant', N_c = 30, h_c = 6.5, N_t = 20):
    """
    Runs MCMC sampling for a Bayesian inverse problem and stores the results in a shared dictionary.

    Parameters:
        my_dictionary :     dict, A shared dictionary to store output samples and metadata, keyed by the `number` index.
        number :            int, An index identifier used for seeding and dictionary keying.
        noise_variance :    float, Variance of the Gaussian noise applied to the true data.
        starting_point :    list or array-like, Initial guess for the MCMC chain.
        proposal_variance : float, Variance of the proposal distribution for MCMC.
        burn_in :           int, optional, Number of initial MCMC samples to discard (default: 300).
        number_samples :    int, optional, Total number of MCMC samples to generate (default: 1000).
        noise_data :        str, optional, File path (relative) to the stored noise realization (default: 'Data/noise_meshA.npy').
        gamma :             str, optional, Type of gamma model to use, e.g., 'constant' or 'quadratic' (default: 'constant').
        N_c :               int, optional, Number of spatial discretization points (default: 30).
        h_c :               float, optional, Coarse spatial grid size (default: 6.5).
        N_t :               int, optional, Number of time discretization steps (default: 20).


    Returns:
        None
    """
    noise_path = os.path.join(script_dir, noise_data)
    bounds = ((1.0,4.0),(3.5,6.5))
    noise = np.load(noise_path)
    if gamma == 'quadratic':
        inverse_solver_bayes_noisy = bayesian_inversion_log([2.0,5.0],gamma_coeffs=[1.04446742, 1.98523748], T=1.5, N_t = N_t, N_c = N_c, h_c = h_c, seed = seeds[number])
        if N_c == 35:
            true_data_path = os.path.join(script_dir, 'Data/new_true_data_meshB_finerTime.npy')
        else:
            true_data_path = os.path.join(script_dir, 'Data/new_true_data_meshA.npy')
        true_data = np.load(true_data_path)
        inverse_solver_bayes_noisy.set_noisy_data(true_data, noise, noise_variance) 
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
    inversion_results = manager.dict()
    processes = list()

    starting_point = [3.5, 6.0]

    tasks = [
        {"target": log_posterior_data_generation, "args": (inversion_results, 0, 0.1, 'Data/noise_meshA.npy', 'quadratic')},
        {"target": generate_samples,              "args": (inversion_results, 3, 0.1, starting_point, 0.005,  1000, 10000, 'Data/noise_meshA.npy', 'quadratic')},
        {"target": generate_samples,              "args": (inversion_results, 4, 0.1, starting_point, 0.001,  1000, 10000, 'Data/noise_meshA.npy', 'quadratic')},
        {"target": generate_samples,              "args": (inversion_results, 5, 0.1, starting_point, 0.005,  1000, 10000, 'Data/noise_meshB_finerTime.npy', 'quadratic', 35, 15.33, 30)},
        {"target": generate_samples,              "args": (inversion_results, 6, 0.1, starting_point, 0.001,  1000, 10000, 'Data/noise_meshB_finerTime.npy', 'quadratic', 35, 15.33, 30)},
    ]


    # Run tasks things in parallel ############################################################################################
    for i, task in enumerate(tasks):
        print(f"Starting process {i}")
        p = mp.Process(target=task["target"], args=task["args"])
        processes.append(p)
        p.start()
        pass 
        
    for process in processes:
        process.join()
        pass

    # Save the results dictionary to the Data folder
    results_path = os.path.join(script_dir, 'Data/new_inversion_results.pkl')
    regular_dictionary = dict(inversion_results)
    with open(results_path, 'wb') as file:
        pickle.dump(regular_dictionary, file)

    print("All Experiments finished")
