"""
Módulo: constantes.py
Descrição: Definição de constantes físicas fundamentais com alta precisão para cálculos quânticos e de semicondutores.
Autor: Luiz Tiago Wilcke
"""

import numpy as np

# Constantes Fundamentais (Sistema SI)
CONSTANTE_PLANCK = 6.62607015e-34  # J.s (h)
CONSTANTE_PLANCK_REDUZIDA = CONSTANTE_PLANCK / (2 * np.pi)  # J.s (hbar)
CARGA_ELEMENTAR = 1.602176634e-19  # C (q)
MASSA_REPOUSO_ELETRON = 9.10938356e-31  # kg (m0)
CONSTANTE_BOLTZMANN = 1.380649e-23  # J/K (k_B)
VELOCIDADE_LUZ_VACUO = 299792458  # m/s (c)
PERMISSIVIDADE_VACUO = 8.8541878128e-12  # F/m (epsilon_0)
PERMEABILIDADE_VACUO = 1.25663706212e-6  # N/A^2 (mu_0) Or 4*pi*1e-7

# Constantes Derivadas e Úteis
EV_PARA_JOULE = CARGA_ELEMENTAR
JOULE_PARA_EV = 1 / EV_PARA_JOULE
KT_300K_EV = (CONSTANTE_BOLTZMANN * 300) * JOULE_PARA_EV  # Energia térmica a 300K em eV (~0.02585 eV)

# Conversões
MICRON_PARA_METRO = 1e-6
NANOMETRO_PARA_METRO = 1e-9
CM_PARA_METRO = 1e-2
METRO_PARA_CM = 100.0

def energia_termica(temperatura_kelvin):
    """Retorna a energia térmica k_B * T em Joules."""
    return CONSTANTE_BOLTZMANN * temperatura_kelvin

def energia_termica_ev(temperatura_kelvin):
    """Retorna a energia térmica k_B * T em elétron-volts."""
    return energia_termica(temperatura_kelvin) * JOULE_PARA_EV
