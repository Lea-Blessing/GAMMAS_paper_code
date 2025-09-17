import numpy as np
from numpy.linalg import norm
from bayesian_inversion_epsilon import *
import scipy.stats as stats
from scipy.optimize import minimize
import math
import matplotlib.pyplot as plt
from scipy.stats import chi2
from matplotlib.patches import Ellipse
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import SymLogNorm
import re
import pickle
import os
from matplotlib.legend_handler import HandlerPatch
from matplotlib.ticker import MultipleLocator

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
def plot_porosity_coefficient(coeffs):
    """
    Plots the diffusion coefficient on unit circle

    Parameters:
        coeffs = coefficient vector with parameters for the diffusion coefficient

    Returns:
        None
    """
    x1 = np.linspace(-1.0, 1.0, 1000) 
    x2 = np.linspace(-1.0, 1.0, 1000)
    extent = [x1[0], x1[-1], x2[0], x2[-1]]

    x1_grid, x2_grid = np.meshgrid(x1, x2)
    epsilon_evals = np.zeros_like(x1_grid)

    for i in range(x1_grid.shape[0]):
        for j in range(x1_grid.shape[1]):
            x = [x1_grid[i, j], x2_grid[i, j]]
            if x[0]**2 + x[1]**2 <= 1.0:
                epsilon_evals[i, j] = coeffs[0] + coeffs[1]*x[0]**2
            else:
                epsilon_evals[i, j] = np.inf
    
    finite_vals = epsilon_evals[np.isfinite(epsilon_evals)]
    vmin, vmax = np.floor(finite_vals.min()), np.ceil(finite_vals.max())
    fig, ax = plt.subplots(figsize=(6,6))
    contour_epsilon = ax.imshow(epsilon_evals, extent=extent,origin='lower',cmap='viridis',interpolation='bilinear',rasterized=True, vmin=vmin, vmax=vmax)
    cbar = plt.colorbar(contour_epsilon,ax=ax, shrink = 0.8205)
    cbar_min, cbar_max = np.min(epsilon_evals), np.max(epsilon_evals[np.isfinite(epsilon_evals)])
    cbar_range = cbar_max - cbar_min
    if cbar_range <= 3.0:
        tick_interval = 0.5
    else:
        tick_interval = 1.0
    
    cbar_ticks = np.arange(np.floor(cbar_min / tick_interval) * tick_interval, np.ceil(cbar_max / tick_interval) * tick_interval + 1, tick_interval)
    cbar.set_ticks(cbar_ticks)
    ax.set_aspect('equal', 'box')
    plt.xlabel(r'$x_1$')
    plt.ylabel(r'$x_2$')
    plt.title(r'Porosity Coefficient')
    ticks = [-0.5,0,0.5,1.0]  
    ax.set_yticks(ticks)
    ax.set_xticks(ticks)

    return

def plot_markov_chains(samples1, samples2, burn_in, legend, y_limits = [(1.0, 4.0),(3.5,6.5)], y_ticks = [(2,3,4),(4,5,6)], title = r'Paths for $\sigma_{\text{prop}} = 1\e-03$'):
    """
    Plots the generated Markov chain path

    Parameters:
        samples:  np array of generated samples
        burn_in:  integer, length of burn-in phase
        legend:   string, 'yes' if we want legend, 'no' if we don't
        y_limits: limits of the y axis of each subfigure
        y_ticks:  list of ticks of the respective y axes
        title:    string, containing the title of the plos

    Returns:
        None
    """
    num_parameters = samples1.shape[1]
    colors = [plt.cm.Blues(0.5), plt.cm.Blues(0.75), plt.cm.Blues(1.0)]
    true_coeffs = [2.0,5.0]
    fig, ax = plt.subplots(num_parameters, 1, figsize=(6, 3 * num_parameters), sharex=True)

    for i in range(num_parameters):
        ax[i].plot(samples1[:, i], color=colors[0], alpha=0.6)
        ax[i].plot(samples2[:, i], color=colors[1], alpha=0.6)
        ax[i].axvspan(0, burn_in, color='gray', alpha=0.2, label='Burn-in')
        running_mean = 1/2 * (np.cumsum(samples1[:, i]) / (np.arange(len(samples1[:, i])) + 1) + np.cumsum(samples2[:, i]) / (np.arange(len(samples1[:, i])) + 1))
        ax[i].plot(running_mean, color='purple', linestyle='--', label='Running Mean')
        ax[i].axhline(true_coeffs[i], color='darkorange', linestyle='--', label=f"$\\underline{{\\epsilon}}^*$")
        if legend == 'no':
            ax[i].set_ylabel(fr'$\underline \epsilon_{i+1}$')

        ax[i].grid(True, linestyle='--', alpha=0.6)
        ax[i].set_ylim(y_limits[i])
        ax[i].set_yticks(y_ticks[i])

        if i == 0:
            ax[i].set_title(title)

    if legend == 'yes':
        ax[0].legend(fontsize='small')

    ax[-1].set_xlabel("Iteration")
    plt.tight_layout()

    return

def generate_data_log_posterior(log_posterior, bounds):
    """
    Generate the evaluations of the log posterior needed for plotting

    Parameters:
        log_posterior: numpy function, log-posterior
        bounds:        bounds for plotted domain

    Returns:
        log_posterior_grid: np array of dimension (32,32)
    """
    epsilon_1_vals = np.linspace(bounds[0][0], bounds[0][1], 32) 
    epsilon_2_vals = np.linspace(bounds[1][0], bounds[1][1], 32)
    epsilon_1_grid, epsilon_2_grid = np.meshgrid(epsilon_1_vals, epsilon_2_vals)
    log_posterior_grid = np.zeros_like(epsilon_1_grid)

    for i in range(epsilon_1_grid.shape[0]):
        for j in range(epsilon_1_grid.shape[1]):
            epsilon = [epsilon_1_grid[i, j], epsilon_2_grid[i, j]]
            log_posterior_grid[i, j] = log_posterior(epsilon)

    return log_posterior_grid

def plot_log_posterior_Bayes(log_posterior_grid, bounds, shift = 0):
    """
    Plots the log-posterior from the Bayesian inversion approach with a logarithmic color bar

    Parameters:
        log_posterior_grid: previously generated log-posterior data
        bounds:             tuple ((a1,b1),(a2,b2)) for plotting on [a1,b1] x [a2,b2]
        shift:              shift needed for colorbar

    Returns:
        None
    """
    epsilon_1_vals = np.linspace(bounds[0][0], bounds[0][1], 32) 
    epsilon_2_vals = np.linspace(bounds[1][0], bounds[1][1], 32)
    epsilon_1_grid, epsilon_2_grid = np.meshgrid(epsilon_1_vals, epsilon_2_vals)

    # Plot the data
    log_posterior_grid_shifted = log_posterior_grid + shift
    extent = [epsilon_1_vals[0], epsilon_1_vals[-1], epsilon_2_vals[0], epsilon_2_vals[-1]]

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
    plt.xticks([1.5,2.0,2.5,3.0,3.5,4.0])
    plt.yticks([4.0,4.5,5.0,5.5,6.0,6.5])
    plt.xlabel(r'$\underline \epsilon_1$')
    plt.ylabel(r'$\underline \epsilon_2$')
    plt.title('Log-Posterior')
    return 

def plot_2D_credible_region(samples, xlim = (2.0, 6.5), ylim = (2.0,6.5), title = 'Credible Set', confidence_level = 0.95):
    """
    Plot the 95% credible region (ellipse) for diffusion coefficients with 2 parameters

    Arguments:
        samples:          np.array of samples generated via Metropolis Hastings
        axis_offset:      offset, characterizes the plotted area
        title:            string, containing the title of the figure
        confidence_level: real number in (0,1), level of credibility
    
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
    plt.scatter(*[2.0,5.0], color='darkorange',marker='x', s = 100,linewidth=3, label=r'$\underline \epsilon^*$', zorder=5)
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
    plt.xlabel(r"$\underline \epsilon_1$")
    plt.ylabel(r"$\underline \epsilon_2$")
    plt.title(title)
    plt.legend(fontsize='small', handler_map={Ellipse: HandlerEllipse()})
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.xlim(xlim[0], xlim[1])
    plt.ylim(ylim[0], ylim[1])
    plt.gca().xaxis.set_major_locator(MultipleLocator(0.5))
    plt.gca().yaxis.set_major_locator(MultipleLocator(0.5))
    plt.tight_layout()

    return



#######################################################################################
# Table Filling
#######################################################################################
def generate_table_epsilon(experiment_data, table_name):
    """
    Generates a latex table for the Bayes Experiment with rounded results

    Parameters:
        experiment_data: 1D proposal variance, 1D burn-in period, 1D number of samples, 1D acceptance rate, 2D sample mean, 1D time, 2D MAP estimate
        table_name: name of the .tex file, eg 'table_bayesian_quadratic.tex'

    Returns:
        None
    """
    with open('Tables/Templates/table_template_bayes.tex', 'r') as file:
        latex_code = file.read()

    for i, data in enumerate(experiment_data):
        latex_code = re.sub(r'\\emptycell\{' + str(i * 7 + 1) + r'\}', f'{data["proposal"]:.0e}', latex_code)
        latex_code = re.sub(r'\\emptycell\{' + str(i * 7 + 2) + r'\}', f'{data["burn-in"]:.0e}', latex_code)
        latex_code = re.sub(r'\\emptycell\{' + str(i * 7 + 3) + r'\}', f'{data["samples"]:.0e}', latex_code)
        latex_code = re.sub(r'\\emptycell\{' + str(i * 7 + 4) + r'\}', f'{data["rate"]:.2f}', latex_code)
        latex_code = re.sub(r'\\emptycell\{' + str(i * 7 + 5) + r'\}', rf'({data["mean"][0]:.4f}, {data["mean"][1]:.4f})', latex_code)
        latex_code = re.sub(r'\\emptycell\{' + str(i * 7 + 6) + r'\}', f'{data["time"]:.2f} s', latex_code)

    with open('Tables/'+table_name, 'w') as file:
        file.write(latex_code)

    return
