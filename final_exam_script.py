#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec  4 19:28:38 2026

@author: ameliagandhi
"""

import numpy as np
import matplotlib.pyplot as plt

#%%

# make a range of temperatures 
T = np.logspace(3, 5, 1000)

# define constants 
h = 6.62607015e-34
m_e = 9.10938e-31
kB = 1.380649e-23

lambda_e = h/np.sqrt(2*np.pi*m_e*kB*T)

n_e = 1e14 * (100**3) # converted to m 

I_H = 13.6 * 1.60218e-19 # convert to J 
I_HeI = 24.58 * 1.60218e-19 # convert to J 
I_HeII = 54.41 * 1.60218e-19 # convert to J 

### HYDROGEN 

# calculate the ratios for the hydrogen ionization states 
nH1_nH0 = 2/(n_e*lambda_e**3) * 1/2 * np.exp(-I_H/(kB*T))

# calculate the ratios needed 
nH0_nH = 1/(1+nH1_nH0)
nH1_nH = 1 - nH0_nH

### HELIUM 

# calculate the ratios for the hydrogen ionization states 
nHe1_nHe0 = 2/(n_e*lambda_e**3) * 2/1 * np.exp(-I_HeI/(kB*T))
nHe2_nHe1 = 2/(n_e*lambda_e**3) * 1/2 * np.exp(-I_HeII/(kB*T))

# calculate the ratios needed 
nHe0_nHe = 1/(1+nHe1_nHe0 + nHe1_nHe0*nHe2_nHe1)
nHe1_nHe = 1/(1+nHe2_nHe1) - nHe0_nHe
nHe2_nHe = 1 - nHe0_nHe - nHe1_nHe

### PLOT 
fig, ax = plt.subplots(1,2, figsize=(12, 5), sharey=True)
fig.subplots_adjust(wspace=0.05)

ax[0].loglog(T, nH0_nH, c='red', label=r'$n_{H}^{0}/n_{H}$')
ax[0].loglog(T, nH1_nH, c='red', linestyle='dashed', label=r'$n_{H}^{+1}/n_{H}$')

ax[1].loglog(T, nHe0_nHe, c='green', label=r'$n_{He}^{0}/n_{He}$')
ax[1].loglog(T, nHe1_nHe, c='green', linestyle='dashed', label=r'$n_{He}^{+1}/n_{He}$')
ax[1].loglog(T, nHe2_nHe, c='green', linestyle=':', label=r'$n_{He}^{+2}/n_{He}$')

# prettify 
ax[0].set_xlabel('Temperature (K)')
ax[1].set_xlabel('Temperature (K)')

ax[0].set_ylabel(r'Fractional Number Densities of Ionization States')
# ax[1].set_ylabel(r'Fractional Number Densities of Ionization States')

ax[0].set_title('H')
ax[1].set_title('He')

ax[0].legend(frameon=False) 
ax[1].legend(frameon=False)

#%%

# Fractional number density ratios 
T = np.logspace(3, 5, 1000)


def calculate_fraction(gi, g1, Ei, E1): 
    E1 = E1 * 1.60218e-19 # convert to J 
    Ei = Ei * 1.60218e-19 # convert to J 
    delE = (Ei - E1) 
    U = g1 + gi * np.exp(-delE/(kB*T))

    return gi/U * np.exp(-delE/(kB*T))

# calculate U for each atom 


nA_nH = calculate_fraction(8, 2, -3.4, -13.6) * nH0_nH
nB_nH = calculate_fraction(9, 1, 20.964, 0) * nHe0_nHe
nC_nH = calculate_fraction(4, 1, 51.02, 0) * nHe0_nHe

# normalize 
nA_nH_norm = nA_nH/np.max(nA_nH)
nB_nH_norm = nB_nH/np.max(nB_nH)
nC_nH_norm = nC_nH/np.max(nC_nH)

fig, ax = plt.subplots(1,1, figsize=(8, 5))
ax.plot(T, nA_nH_norm, label=r'$n_A/n_H$')
ax.plot(T, nB_nH_norm, label=r'$n_B/n_H$')
ax.plot(T, nC_nH_norm, label=r'$n_C/n_H$')

# prettify 
ax.set_xscale('log')
ax.set_xlabel('Temperature (K)')
ax.set_ylabel('Normalized Fractional Number Density')
ax.legend(frameon=False)

