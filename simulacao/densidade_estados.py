"""
Módulo: densidade_estados.py
Descrição: Cálculo da Densidade Efetiva de Estados (Nc, Nv) nas bandas de condução e valência.
           Utiliza massas efetivas dependentes da temperatura para maior precisão.
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from .constantes import (
    CONSTANTE_PLANCK_REDUZIDA,
    CONSTANTE_BOLTZMANN,
    MASSA_REPOUSO_ELETRON,
    JOULE_PARA_EV,
    EV_PARA_JOULE
)
from .massa_efetiva import (
    massa_efetiva_eletron_dos,
    massa_efetiva_buraco_dos
)

def densidade_estados_conducao(temperatura):
    """
    Calcula a densidade efetiva de estados na banda de condução (Nc).
    Nc = 2 * (2 * PI * m_dos_e * k * T / h^2)^(3/2)
    Mas usando hbar: Nc = 2 * (m_dos_e * k * T / (2 * PI * hbar^2))^(3/2) -> Conferir fator 2pi
    Forma padrão: Nc = 2 * (2 * pi * m_dos * k * T / h^2)^(3/2)
    
    Args:
        temperatura (float): Temperatura em K.
        
    Returns:
        float: Nc em cm^-3.
    """
    # Constantes em SI
    k_T = CONSTANTE_BOLTZMANN * temperatura
    m_dos_e = massa_efetiva_eletron_dos(temperatura) * MASSA_REPOUSO_ELETRON
    h_bar = CONSTANTE_PLANCK_REDUZIDA
    
    # Pré-fator para conversão (1/m^3 para 1/cm^3)
    fator_conversao = 1e-6
    
    # Cálculo em SI (m^-3)
    # Fórmula: Nc = 2 * ( (m_e * k * T) / (2 * pi * hbar^2) )^(3/2)
    # Re-checando com a forma usual h: Nc = 2 * (2 * pi * m * k * T / h^2)^(3/2)
    
    # Vamos usar a forma com hbar para precisão numérica direta
    # (m kT / 2 pi hbar^2)
    termo = (m_dos_e * k_T) / (2 * np.pi * h_bar**2)
    Nc_si = 2 * np.power(termo, 1.5)
    
    return Nc_si * fator_conversao

def densidade_estados_valencia(temperatura):
    """
    Calcula a densidade efetiva de estados na banda de valência (Nv).
    
    Args:
        temperatura (float): Temperatura em K.
        
    Returns:
        float: Nv em cm^-3.
    """
    k_T = CONSTANTE_BOLTZMANN * temperatura
    m_dos_h = massa_efetiva_buraco_dos(temperatura) * MASSA_REPOUSO_ELETRON
    h_bar = CONSTANTE_PLANCK_REDUZIDA
    fator_conversao = 1e-6
    
    termo = (m_dos_h * k_T) / (2 * np.pi * h_bar**2)
    Nv_si = 2 * np.power(termo, 1.5)
    
    return Nv_si * fator_conversao
