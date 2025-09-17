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

def generate_samples(my_dictionary, number, noise_variance, starting_points, proposal_variance, burn_in = 300, number_samples = 1000, noise_data = 'Data/noise_meshA.npy', gamma = 'constant', N_c = 30, h_c = 6.5, N_t = 20):
    """
    Generates MCMC samples for a Bayesian inverse problem and stores them in a shared dictionary.

    Parameters:
        my_dictionary :     dict, A shared dictionary to store the generated samples and metadata.
        number :            int, An identifier for the current sample run (used for indexing and randomness).
        noise_variance :    float, The variance of the additive Gaussian noise on the data.
        starting_points :   list or array-like, A list of initial guesses for the MCMC sampler.
        proposal_variance : float, The variance used in the proposal distribution of the MCMC algorithm.
        burn_in :           int, optional, The number of initial samples to discard (default is 300).
        number_samples :    int, optional, The total number of MCMC samples to generate (default is 1000).
        noise_data :        str, optional, Path to the numpy file containing noise realization (default is 'Data/noise_meshA.npy').
        gamma :             str, optional, Type of gamma model to use ('constant' or 'quadratic'; default is 'constant').
        N_c :               int, optional, Number of spatial discretization cells (default is 30).
        h_c :               float, optional, Coarse mesh size (default is 6.5).
        N_t :               int, optional, Number of time steps (default is 20).

    Returns:
        None
    """
      
    noise_path = os.path.join(script_dir, noise_data)
    bounds = ((1.0,4.0),(3.5,6.5))
    noise = np.load(noise_path)
    if gamma == 'quadratic':
        inverse_solver_bayes_noisy = bayesian_inversion_log([2.0,5.0],gamma_coeffs=[1.04446742, 1.98523748], T=1.5, N_t = N_t, N_c = N_c, h_c = h_c, seed = seeds[number])
        if N_c == 35:
            true_data_path = os.path.join(script_dir, 'Data/true_data_meshB_finerTime.npy')
        else:
            true_data_path = os.path.join(script_dir, 'Data/true_data_meshA.npy')
        true_data = np.load(true_data_path)
        inverse_solver_bayes_noisy.set_noisy_data(true_data, noise, noise_variance) 
    inverse_solver_bayes_noisy.set_specifications(proposal_variance, bounds, burn_in = burn_in, noise = 'true')
    starttime = time.time()
    samples = inverse_solver_bayes_noisy.generate_samples(number_samples, starting_points[number%2])
    endtime = time.time() - starttime
    acceptance_vec = inverse_solver_bayes_noisy.acceptance_vector
    my_dictionary[number] = samples, endtime, acceptance_vec

    return


if __name__ == "__main__":

    # Start multiprocessing
    manager = mp.Manager()
    inversion_results = manager.dict()
    processes = list()

    starting_points = [[1.5, 4.0], [3.5,6.0]]

    
    tasks = [
        {"target": generate_samples,              "args": (inversion_results, 0, 0.1, starting_points, 0.005,  0, 2000, 'Data/noise_meshA.npy', 'quadratic')},
        {"target": generate_samples,              "args": (inversion_results, 1, 0.1, starting_points, 0.005,  0, 2000, 'Data/noise_meshA.npy', 'quadratic')},
        {"target": generate_samples,              "args": (inversion_results, 2, 0.1, starting_points, 0.001,  0, 2000, 'Data/noise_meshA.npy', 'quadratic')},
        {"target": generate_samples,              "args": (inversion_results, 3, 0.1, starting_points, 0.001,  0, 2000, 'Data/noise_meshA.npy', 'quadratic')},
        {"target": generate_samples,              "args": (inversion_results, 4, 0.1, starting_points, 0.005,  0, 2000, 'Data/noise_meshB_finerTime.npy', 'quadratic', 35, 15.33, 30)},
        {"target": generate_samples,              "args": (inversion_results, 5, 0.1, starting_points, 0.005,  0, 2000, 'Data/noise_meshB_finerTime.npy', 'quadratic', 35, 15.33, 30)},
        {"target": generate_samples,              "args": (inversion_results, 6, 0.1, starting_points, 0.001,  0, 2000, 'Data/noise_meshB_finerTime.npy', 'quadratic', 35, 15.33, 30)},
        {"target": generate_samples,              "args": (inversion_results, 7, 0.1, starting_points, 0.001,  0, 2000, 'Data/noise_meshB_finerTime.npy', 'quadratic', 35, 15.33, 30)},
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
    results_path = os.path.join(script_dir, 'Data/preparations.pkl')
    regular_dictionary = dict(inversion_results)
    with open(results_path, 'wb') as file:
        pickle.dump(regular_dictionary, file)

    print("All Experiments finished")