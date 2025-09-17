import numpy as np
from numpy.linalg import norm
from forward_problem_bayes import *
import scipy.stats as stats
from scipy.optimize import minimize
import math
import matplotlib.pyplot as plt
from scipy.stats import chi2
from matplotlib.patches import Ellipse
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import SymLogNorm
import re
from matplotlib.legend_handler import HandlerPatch
from matplotlib.ticker import MultipleLocator

# For nice plots
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "STIXGeneral",
    "font.size": 20,
    "mathtext.fontset": "stix",
    "axes.titlesize": 25,
    "axes.titlepad": 25
})

###########################################################################################
# Plot Functions
###########################################################################################
def plot_diffusion_coefficient(coeff_shape, coeffs):
    """
    Plots the diffusion coefficient on unit circle

    Parameters:
        coeff_shape: 'quadratic', 'trigonometric' or 'high-dimensional'
        coeffs = coefficient vector with parameters for the diffusion coefficient

    Returns:
        None
    """
    x1 = np.linspace(-1.0, 1.0, 1000) 
    x2 = np.linspace(-1.0, 1.0, 1000)
    extent = [x1[0], x1[-1], x2[0], x2[-1]]

    x1_grid, x2_grid = np.meshgrid(x1, x2)
    gamma_evals = np.zeros_like(x1_grid)

    for i in range(x1_grid.shape[0]):
        for j in range(x1_grid.shape[1]):
            x = [x1_grid[i, j], x2_grid[i, j]]
            if x[0]**2 + x[1]**2 <= 1.0:
                if coeff_shape == 'quadratic':
                    gamma_evals[i, j] = coeffs[0] + coeffs[1]*x[0]**2
                elif coeff_shape == 'trigonometric':
                     gamma_evals[i, j] = coeffs[0]*np.sin(2*np.pi*x[0])**2 + coeffs[1]*np.cos(2*np.pi*x[0])*np.sin(2*np.pi*x[1]*x[0]) +10.0
                else:
                    gamma_evals[i, j] = coeffs[0]*np.sin(2*np.pi*x[0]*x[1])**2 + coeffs[1]*x[1]**2 + coeffs[2]*np.exp(-5*(x[0]**2+x[1]**2)) + coeffs[3]*cos(0.5*np.pi*x[0]) + coeffs[4]
            else:
                gamma_evals[i, j] = np.inf
    
    finite_vals = gamma_evals[np.isfinite(gamma_evals)]
    vmin, vmax = np.floor(finite_vals.min()), np.ceil(finite_vals.max())
    fig, ax = plt.subplots(figsize=(6,6))
    contour_gamma = ax.imshow(gamma_evals, extent=extent,origin='lower',cmap='viridis',interpolation='bilinear',rasterized=True, vmin=vmin, vmax=vmax)
    cbar = plt.colorbar(contour_gamma,ax=ax, shrink = 0.8205)
    cbar_min, cbar_max = np.min(gamma_evals), np.max(gamma_evals[np.isfinite(gamma_evals)])
    cbar_range = cbar_max - cbar_min
    if cbar_range <= 3.0:
        tick_interval = 0.5
    else:
        tick_interval = 1.0
    
    cbar_ticks = np.arange(np.floor(cbar_min / tick_interval) * tick_interval , np.ceil(cbar_max / tick_interval) * tick_interval + 1, tick_interval)
    cbar.set_ticks(cbar_ticks)
    ax.set_aspect('equal', 'box')
    plt.xlabel(r'$x_1$')
    plt.ylabel(r'$x_2$')
    plt.title('Diffusion Coefficient')
    x_ticks = [-0.5,0.0,0.5,1.0]  
    ax.set_xticks(x_ticks)
    ax.set_yticks(x_ticks)

    return

# Classical inversion plot functions #####################################################
def plot_classical_forward_map(forward_map, bounds, title = 'Target Function'):
    """
    Plots the classical forward map, with or without noise on a specified range

    Parameters:
        forward_map: python function for the forward map of the correct forward solver object
        bounds:      tuples ((a1,b1),(a2,b2)) for plotting on the domain [a1,b1] x [a2,b2]
        title:       string, contains title of the figure

    Returns:
        None
    """
    gamma_1_vals = np.linspace(bounds[0][0], bounds[0][1], 50) 
    gamma_2_vals = np.linspace(bounds[1][0], bounds[1][1], 50)

    gamma_1_grid, gamma_2_grid = np.meshgrid(gamma_1_vals, gamma_2_vals)
    extent = [gamma_1_vals[0], gamma_1_vals[-1], gamma_2_vals[0], gamma_2_vals[-1]]
    forward_map_grid = np.zeros_like(gamma_1_grid)

    for i in range(gamma_1_grid.shape[0]):
        for j in range(gamma_1_grid.shape[1]):
            gamma = [gamma_1_grid[i, j], gamma_2_grid[i, j]]
            forward_map_grid[i, j] = forward_map(gamma)
    
    fig, ax = plt.subplots(figsize=(6, 6))
    contour = ax.imshow(forward_map_grid, extent=extent,origin='lower',cmap='viridis_r',interpolation='bilinear',rasterized=True)
    cbar = plt.colorbar(contour,ax=ax,shrink = 0.8205)
    cbar_min, cbar_max = np.min(forward_map_grid), np.max(forward_map_grid)
    cbar_range = cbar_max - cbar_min
    if cbar_range <= 300:
        tick_interval = 50
    else:
        tick_interval = 100
    ax.set_aspect('equal', 'box')
    cbar_ticks = np.arange(np.floor(cbar_min / tick_interval) * tick_interval,
                       np.ceil(cbar_max / tick_interval) * tick_interval + 1,
                       tick_interval)
    cbar.set_ticks(cbar_ticks)
    min_val, max_val = int(np.floor(min(gamma_1_vals.min(), gamma_2_vals.min()))), int(np.ceil(max(gamma_1_vals.max(), gamma_2_vals.max())))
    ticks = np.arange(min_val+1, max_val + 1, 1)
    plt.xticks(ticks)
    plt.yticks(ticks)
    plt.xlabel(r'$\underline \gamma_1$')
    plt.ylabel(r'$\underline \gamma_2$')
    plt.title(title)

    return

def plot_iteration_points(result,iteration_points,y_ticks, y_limits = [(0.5,3.5),(0.5,3.5)]):
    """
    Plot the iterations of the minimization method and the values of the true parameters

    Parameters:
        result:           result of the optimization, .x gives minimizer, .fun gives minimum
        iteration_points: list of all iteration points during minimization
        y_ticks:          np array of ticks of the y axis
        y_limits:         list of p tuples of the axis limits of the y axis of each subplot

    Returns:
        None
    """
    num_dimensions = iteration_points.shape[1]
    num_iterations = iteration_points.shape[0]
    true_coeffs = [1.0,2.0]
    

    if num_iterations <= 12:
                tick_interval = 2
    elif num_iterations <= 30:
                tick_interval = 5
    elif num_iterations <= 100:
                tick_interval = 10
    elif num_iterations <= 400:
                tick_interval = 50
    else:
        tick_interval = 100

    plt.figure(figsize=(6, 3* num_dimensions))

    for i in range(num_dimensions):
        plt.subplot(num_dimensions, 1, i + 1)
        plt.plot(iteration_points[:, i])
        plt.axhline(true_coeffs[i], color='darkorange', linestyle='--', label=f"$\\underline{{\\gamma}}^*_{i+1}$")
        plt.ylabel(f"$\\underline{{\\gamma}}_{i+1}$")
        plt.legend(fontsize='small')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.ylim(y_limits[i])
        plt.yticks(y_ticks[i])
        if i == 0:
            plt.title("Convergence of Parameters") 
        if i < num_dimensions - 1:  
            plt.xticks(ticks=np.arange(0, math.ceil(num_iterations / tick_interval) * tick_interval, step= tick_interval), labels=[], rotation=0)
        else:
            plt.xticks(ticks=np.arange(0, math.ceil(num_iterations / tick_interval) * tick_interval, step= tick_interval)) 
            plt.xlabel("Iteration")

    plt.tight_layout()

    return

# Bayesian inversion plot functions ######################################################
def generate_data_log_posterior(log_posterior, bounds):
    """
    generates the data for plotting the log-posterior

    Parameters: 
        log_posterior: python function for log-posterior
        bounds:        tuple ((a1,b1),(a2,b2)) for plotting on [a1,b1] x [a2,b2]

    Returns:
        np array of dimension (50,50) containing log-posterior evaluations
    """
    # Generate the data
    gamma_1_vals = np.linspace(bounds[0][0], bounds[0][1], 50) 
    gamma_2_vals = np.linspace(bounds[1][0], bounds[1][1], 50)
    gamma_1_grid, gamma_2_grid = np.meshgrid(gamma_1_vals, gamma_2_vals)
    log_posterior_grid = np.zeros_like(gamma_1_grid)

    for i in range(gamma_1_grid.shape[0]):
        for j in range(gamma_1_grid.shape[1]):
            gamma = [gamma_1_grid[i, j], gamma_2_grid[i, j]]
            log_posterior_grid[i, j] = log_posterior(gamma)

    return log_posterior_grid

def plot_log_posterior_Bayes(log_posterior_grid, bounds, shift = 0):
    """
    Plots the log-posterior from the Bayesian inversion approach with a logarithmic color bar

    Parameters:
        log_posterior: previously generated log-posterior data
        bounds:        tuple ((a1,b1),(a2,b2)) for plotting on [a1,b1] x [a2,b2]
        shift:         needed shift for the scaled colorbar 

    Returns:
        None
    """
    gamma_1_vals = np.linspace(bounds[0][0], bounds[0][1], 50) 
    gamma_2_vals = np.linspace(bounds[1][0], bounds[1][1], 50)
    gamma_1_grid, gamma_2_grid = np.meshgrid(gamma_1_vals, gamma_2_vals)

    # Plot the data
    log_posterior_grid_shifted = log_posterior_grid + shift
    extent = [gamma_1_vals[0], gamma_1_vals[-1], gamma_2_vals[0], gamma_2_vals[-1]]

    fig, ax = plt.subplots(figsize=(6,6))
    norm = SymLogNorm(linthresh=1, linscale=1, vmin=np.min(log_posterior_grid_shifted), vmax=np.max(log_posterior_grid_shifted))
    contour = ax.imshow(log_posterior_grid_shifted, extent=extent,origin='lower',cmap='viridis',norm=norm,interpolation='bilinear',rasterized=True)
    # Set logarithmic colorbar with equidistant ticks
    cbar = plt.colorbar(contour,ax=ax,shrink = 0.8205)
    abs_data = np.abs(log_posterior_grid_shifted)
    raw_ticks_positive = np.logspace(np.log10(np.min(abs_data)), np.log10(np.max(abs_data)), num=6)  # Logarithmic ticks
    raw_ticks = -1*raw_ticks_positive
    normalized_ticks = norm(raw_ticks)  
    cbar.ax.yaxis.set_ticks(normalized_ticks) 
    cbar.ax.yaxis.set_ticklabels([f"{t - shift:.0f}" for t in raw_ticks])
    # Set the plot to be a square with the same ticks for the x and y axis
    ax.set_aspect('equal', 'box')
    min_val, max_val = np.ceil(gamma_1_vals.min()+0.1), np.ceil(gamma_1_vals.max())
    ticks = np.arange(min_val, max_val+0.1, 1.0)
    plt.xticks(ticks)
    plt.xlabel(r'$\underline \gamma_1$')
    plt.ylabel(r'$\underline \gamma_2$')
    plt.title('Log-Posterior')
    return

def generate_multiple_markov_chains(solver, proposal, bounds, number_samples, starting_points):
    """
    Generate 2 Markov chains with given proposal variance

    Parameters:
        solver:         log_inverse_solver_quadratic or _trigonometic or _highdim
        proposal:       proposal variance \sigma^2, ie 0.001 ir so
        bounds:         bounds for prior
        number_samples: length of Markov chain
        starting_point: p-dimensional np array where the markov chain starts
    
    Returns:
        samples1, samples2, samples3: samples of the three markov chains
    """
    solver.set_specifications(proposal, bounds, burn_in = 0, noise = 'true')
    samples1 = solver.generate_samples(number_samples, starting_points[0])
    samples2 = solver.generate_samples(number_samples, starting_points[1])

    return samples1, samples2
       
def plot_markov_chains(samples1, samples2, burn_in, legend, title, y_ticks, y_limits):
    """
    Plots the Markov chain trace for three separate sample chains, highlights the burn-in phase,
    and includes an overall running mean across chains.

    Parameters:
        samples1, samples2, samples3: np arrays of samples generated via Metropolis Hastings, each including the burn-in phase
        burn_in:                      integer, length of burn-in phase
        legend:                       string, 'yes' adds legend, 'no' means no legend
        title:                        string, contains the title of the figure
        y_ticks:                      np array of ticks of the y axis
        y_limits:                     list of p tuples of the axis limits of the y axis of each subplot
    
    Returns:
        None
    """
    num_parameters = samples1.shape[1]
    colors = [plt.cm.Blues(0.5), plt.cm.Blues(0.75), plt.cm.Blues(1.0)]
    if num_parameters == 2:
        true_coeffs = [1.0,2.0]
    if num_parameters == 5:
        true_coeffs = [5.0,2.0,1.0,1.0,3.0]

    # Create figure with a flexible number of subplots
    fig, ax = plt.subplots(num_parameters, 1, figsize=(6, 3 * num_parameters), sharex=True)

    # Loop over each parameter
    for i in range(num_parameters):
        # Plot the trace of each parameter for each chain
        ax[i].plot(samples1[:, i], color=colors[0], alpha=0.6)
        ax[i].plot(samples2[:, i], color=colors[1], alpha=0.6)
        ax[i].axhline(true_coeffs[i], color='darkorange', linestyle='--', label=f"$\\underline{{\\gamma}}^*$")
        # Shade burn-in region
        ax[i].axvspan(0, burn_in, color='gray', alpha=0.2, label='Burn-in')

        # Compute running means for each chain
        running_mean1 = np.cumsum(samples1[:, i]) / (np.arange(len(samples1[:, i])) + 1)
        running_mean2 = np.cumsum(samples2[:, i]) / (np.arange(len(samples2[:, i])) + 1)

        # Calculate overall running mean
        overall_running_mean = (running_mean1 + running_mean2) / 2

        # Plot the overall running mean
        ax[i].plot(overall_running_mean, color='purple', linestyle='--', label='Running Mean')

        # Labels and titles
        if legend == 'no':
            ax[i].set_ylabel(fr'$\underline \gamma_{i+1}$')
        ax[i].grid(True, linestyle='--', alpha=0.6)
        ax[i].set_yticks(y_ticks[i])
        ax[i].set_ylim(y_limits[i])
        # Set title only for the first subplot
        if i == 0:
            ax[i].set_title(title)

    if legend == 'yes':
        ax[0].legend(fontsize='small')

    # Label x-axis on the last subplot only
    ax[-1].set_xlabel("Iteration")

    # Adjust layout
    plt.tight_layout()

    return

def plot_2D_credible_region(samples, xlim = (2.0, 6.5), ylim = (2.0,6.5), title = 'Credible Set', confidence_level = 0.95):
    """
    Plot the 95% credible region (ellipse) for diffusion coefficients with 2 parameters

    Arguments:
        samples:     np.array of samples generated via Metropolis Hastings
        axis_offset: offset, characterizes the plotted area
        title:       string, containing the title of the figure
    
    Returns:
        None
    """
    posterior_mean = np.mean(samples, axis=0)[:2]
    posterior_cov = np.cov(samples[:, :2], rowvar=False)

    # Confidence level scaling factor for 95% confidence ellipsoid
    chi2_val = chi2.ppf(confidence_level, df=2)
    scale_factor = np.sqrt(chi2_val)

    # Compute eigenvalues and eigenvectors for the covariance matrix
    eigvals, eigvecs = np.linalg.eigh(posterior_cov)
    order = eigvals.argsort()[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    # Width and height of the ellipse
    width, height = 2 * scale_factor * np.sqrt(eigvals)

    # Angle of the ellipse in degrees
    angle = np.degrees(np.arctan2(*eigvecs[:, 0][::-1]))

    # Plot the samples, mean, and the ellipsoid
    plt.figure(figsize=(6, 6))
    plt.scatter(samples[:, 0], samples[:, 1], alpha=0.1)
    plt.scatter(*posterior_mean, color='red', label='Sample Mean', zorder=5)
    plt.scatter(*[1.0,2.0], color='darkorange',marker='x', s = 100,linewidth=3, label=r'$\underline \gamma^*$', zorder=5)
    ellipse = Ellipse(xy=posterior_mean, width=width, height=height, angle=angle,
                  edgecolor='purple', fc='None',linestyle='--', lw=2, label=f'Credible Set')
    plt.gca().add_patch(ellipse)
    
    class HandlerEllipse(HandlerPatch):
        def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
            center = 0.5 * width, 0.5 * height
            p = Ellipse(xy=center, width=width, height=height,
                        angle=0, edgecolor=orig_handle.get_edgecolor(),
                        linestyle=orig_handle.get_linestyle(),
                        linewidth=orig_handle.get_linewidth(),
                        facecolor='none', transform=trans)
            return [p]

    # Labels and legend
    plt.xlabel(r"$\underline \gamma_1$")
    plt.ylabel(r"$\underline \gamma_2$")
    plt.title(title)
    plt.legend(fontsize='small', handler_map={Ellipse: HandlerEllipse()})
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.xlim(xlim[0], xlim[1])
    plt.ylim(ylim[0], ylim[1])
    plt.gca().xaxis.set_major_locator(MultipleLocator(0.2))
    plt.gca().yaxis.set_major_locator(MultipleLocator(0.2))
    plt.tight_layout()

    return


#######################################################################################
# Table Filling
#######################################################################################
def generate_table_classical_inversion(experiment_data_noise_free, table_name):
    """
    Generates a latex table from the classical experiment data with and without noise and rounds the results to 4 decimal places

    Parameters:
        experiment_data: dictionary with 2D initial_guess, 2D minimizer, 1D minimum and 1D time
        table_name: name of latex table, ie 'table_classical.tex', automatically does the right path
    
    Returns:
        None
    """
    
    with open('Tables/Templates/Tables_rounded/table_template_classical_inversion.tex', 'r') as file:
        latex_code = file.read()

    for i, data in enumerate(experiment_data_noise_free):
        latex_code = re.sub(r'\\emptycell\{' + str(i * 4 + 1) + r'\}', f'({data["initial_guess"][0]:.4f}, {data["initial_guess"][1]:.4f})', latex_code)
        latex_code = re.sub(r'\\emptycell\{' + str(i * 4 + 2) + r'\}', f'({data["minimizer"][0]:.4f}, {data["minimizer"][1]:.4f})', latex_code)
        latex_code = re.sub(r'\\emptycell\{' + str(i * 4 + 3) + r'\}', f'{data["minimum"]:.2e}', latex_code)
        latex_code = re.sub(r'\\emptycell\{' + str(i * 4 + 4) + r'\}', f'{data["time"]:.2f} s', latex_code)

    with open('Tables/Tables_classical_inversion/'+table_name, 'w') as file:
        file.write(latex_code)

    return

def generate_table_bayesian_inversion(experiment_data, table_name):
    """
    Generates a latex table for the Bayes Experiment with rounded results

    Parameters:
        experiment_data: 1D proposal variance, 1D burn-in period, 1D number of samples, 1D acceptance rate, 2D sample mean, 1D time, 2D MAP estimate
        table_name: name of the .tex file, eg 'table_bayesian_quadratic.tex'

    Returns:
        None
    """
    with open('Tables/Templates/Tables_rounded/table_template_bayes.tex', 'r') as file:
        latex_code = file.read()

    for i, data in enumerate(experiment_data):
        latex_code = re.sub(r'\\emptycell\{' + str(i * 7 + 1) + r'\}', f'{data["proposal"]:.0e}', latex_code)
        latex_code = re.sub(r'\\emptycell\{' + str(i * 7 + 2) + r'\}', f'{data["burn-in"]:.0e}', latex_code)
        latex_code = re.sub(r'\\emptycell\{' + str(i * 7 + 3) + r'\}', f'{data["samples"]:.0e}', latex_code)
        latex_code = re.sub(r'\\emptycell\{' + str(i * 7 + 4) + r'\}', f'{data["rate"]:.2f}', latex_code)
        latex_code = re.sub(r'\\emptycell\{' + str(i * 7 + 5) + r'\}', rf'({data["mean"][0]:.4f}, {data["mean"][1]:.4f})', latex_code)
        latex_code = re.sub(r'\\emptycell\{' + str(i * 7 + 6) + r'\}', f'{data["time"]:.2f} s', latex_code)
        if i%2 == 0:
            latex_code = re.sub(r'\\emptycell\{' + str(i * 7 + 7) + r'\}', rf'({data["MAP"][0]:.4f}, {data["MAP"][1]:.4f})', latex_code)

    with open('Tables/Tables_bayesian_inversion/'+table_name, 'w') as file:
        file.write(latex_code)

    return