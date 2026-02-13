"""
Módulo: mobilidade_rede.py
Descrição: Cálculo da mobilidade de portadores em Silício intrínseco limitada por espalhamento de fônons (Lattice Scattering).
           Utiliza modelos de Klaassen ou dependência de potência de temperatura.
Autor: Luiz Tiago Wilcke
"""

import numpy as np

def mobilidade_rede_eletron(temperatura):
    """
    Mobilidade de elétrons limitada por espalhamento de rede (mu_L_n).
    Modelo baseado em Klaassen (1992) para maior precisão.
    
    Args:
        temperatura (float): Temperatura em K.
        
    Returns:
        float: Mobilidade em cm^2/V.s
    """
    # Valor padrão a 300K: ~1417 cm^2/V.s (Jacoboni et al.)
    mu_max = 1417.0
    theta = 2.285  # Expoente de temperatura
    
    # mu_L = mu_max * (T/300)^-theta
    mu_L = mu_max * np.power(temperatura / 300.0, -theta)
    
    return mu_L

def mobilidade_rede_buraco(temperatura):
    """
    Mobilidade de buracos limitada por espalhamento de rede (mu_L_p).
    
    Args:
        temperatura (float): Temperatura em K.
        
    Returns:
        float: Mobilidade em cm^2/V.s
    """
    # Valor padrão a 300K: ~470.5 cm^2/V.s
    mu_max = 470.5
    theta = 2.247  # Expoente de temperatura
    
    mu_L = mu_max * np.power(temperatura / 300.0, -theta)
    
    return mu_L
