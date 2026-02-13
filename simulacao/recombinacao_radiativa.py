"""
Módulo: recombinacao_radiativa.py
Descrição: Cálculo da taxa de recombinação radiativa (Band-to-Band).
           R_rad = B * (n * p - ni^2)
           Onde B é o coeficiente de recombinação radiativa, dependente da temperatura.
Autor: Luiz Tiago Wilcke
"""

import numpy as np

def coeficiente_recombinacao_radiativa(temperatura):
    """
    Retorna o coeficiente B(T) para o Silício.
    
    Args:
        temperatura (float): Temperatura em K.
        
    Returns:
        float: Coeficiente B em cm^3/s.
    """
    # Valor a 300K: ~4.73e-15 cm^3/s (Green e Keevers 1995)
    # Dependência com T: B(T) ~ T^-1.5 ou ajustada.
    # Modelo de Schlangenicuf (aprox):
    B_300 = 4.73e-15
    return B_300 * (300.0 / temperatura)**1.5

def taxa_recombinacao_radiativa(n, p, ni, temperatura=300):
    """
    Calcula a taxa de recombinação radiativa líquida U_rad.
    
    Args:
        n (float or array): Concentração de elétrons (cm^-3).
        p (float or array): Concentração de buracos (cm^-3).
        ni (float): Concentração intrínseca (cm^-3).
        temperatura (float): Temperatura em K.
        
    Returns:
        float or array: Taxa de recombinação U_rad (cm^-3 s^-1).
    """
    B = coeficiente_recombinacao_radiativa(temperatura)
    
    # U = B * (np - ni^2)
    U_rad = B * (n * p - ni**2)
    
    return U_rad
