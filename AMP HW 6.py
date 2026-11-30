#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov 29 19:10:45 2026

@author: ameliagandhi
"""

import numpy as np 
import matplotlib.pyplot as plt 
import scipy



#%%

# define frequency values 

q = np.linspace(-2, 2, 100) 
v0 = 1
veq = 1
R = 1

def lorentzian(z, y, e, vi, a=.1): 
    vLOS = -veq * y/R * (1+ e*z**2/R**2)
    vobs = v0 * (1 - vLOS)
    x= vi - vobs
    return a/np.pi / (x**2 + a**2)
    
fig, ax = plt.subplots(1, 1, figsize=(12, 6))

# integrate the lorentzian 
for e in [-.8, -.4, 0, .4, .8]:
    
    profile = [] 
    for qi in q: 
        vi = v0 + qi*veq
        f = lambda z, y: lorentzian(z, y, e=e, vi=vi)
        bound_lower = lambda y: -np.sqrt(R**2 - y**2)
        bound_upper = lambda y: np.sqrt(R**2 - y**2)
        integral, err = scipy.integrate.dblquad(f, -R, R, bound_lower, bound_upper)
        profile.append(integral)
    
    ax.plot(q, np.array(profile)/(np.pi * R**2), label=e)
    
ax.legend() 
ax.set_aspect('equal')
ax.set_xlim(-3, 3)
ax.set_xlabel('q')
ax.set_ylabel('Profile')