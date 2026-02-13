"""
Módulo: mobilidade_impurezas.py
Descrição: Cálculo da mobilidade limitada por espalhamento de impurezas ionizadas (Ionized Impurity Scattering).
           Utiliza o modelo de Brooks-Herring estendido.
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from .constantes import (
    CONSTANTE_BOLTZMANN,
    CARGA_ELEMENTAR,
    CONSTANTE_PLANCK_REDUZIDA,
    PERMISSIVIDADE_VACUO
)
from .silicio_props import PERMISSIVIDADE_SI
from .massa_efetiva import (
    massa_efetiva_condutividade_eletron,
    massa_efetiva_condutividade_buraco
)

def mobilidade_brooks_herring(temperatura, N_ion, portador='eletron', massa_efetiva=None):
    """
    Calcula mobilidade de Brooks-Herring.
    
    Args:
        temperatura (float): Temperatura em K.
        N_ion (float): Concentração de impurezas ionizadas (cm^-3).
        portador (str): 'eletron' ou 'buraco'.
        massa_efetiva (float): Opcional, massa efetiva relativa.
        
    Returns:
        float: Mobilidade mu_I em cm^2/V.s.
    """
    if N_ion < 1e12:
        return 1e6 # Muito alta, dominada pela rede
        
    # Converter N_ion para m^-3
    Ni_si = N_ion * 1e6
    
    if massa_efetiva is None:
        if portador == 'eletron':
            m_star = massa_efetiva_condutividade_eletron(temperatura) * 9.109e-31
        else:
            m_star = massa_efetiva_condutividade_buraco(temperatura) * 9.109e-31
    else:
        m_star = massa_efetiva * 9.109e-31
        
    k_T = CONSTANTE_BOLTZMANN * temperatura
    q = CARGA_ELEMENTAR
    eps = PERMISSIVIDADE_SI
    hbar = CONSTANTE_PLANCK_REDUZIDA
    
    # Termo de blindagem (screening length inversed squared -> beta^2)
    # L_D = sqrt( eps * kT / (q^2 * n') ) -> Debye length
    # b_BH = 8 * m * L_D^2 * E / hbar^2 ...
    # Mas usaremos a forma direta para b
    # b = (24 * m * eps * (kT)^2) / (hbar^2 * q^2 * n')
    # n' aqui é a concentração de triagem. Em regime não degenerado ~ N_ion.
    
    numerador_b = 24.0 * m_star * eps * (k_T**2)
    denominador_b = (hbar**2) * (q**2) * Ni_si
    b = numerador_b / denominador_b
    
    # Fator logarítmico de blindagem
    # f(b) = ln(1+b) - b/(1+b)
    f_b = np.log(1.0 + b) - (b / (1.0 + b))
    
    # Pré-fator Brooks-Herring
    # mu_BH = (2^7/2 * eps^2 * (kT)^3/2) / (pi^3/2 * Z^2 * e^3 * m^1/2 * Ni * f(b))
    # assumindo Z=1 (impurezas monovalentes)
    
    numerador_mu = (2.0**3.5) * (eps**2) * (k_T**1.5)
    denominador_mu = (np.pi**1.5) * (q**3) * (m_star**0.5) * Ni_si * f_b
    
    mu_si = numerador_mu / denominador_mu
    
    # Converter m^2/V.s para cm^2/V.s
    return mu_si * 1e4
